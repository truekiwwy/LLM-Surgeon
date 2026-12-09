//! One GGUF from a split model (`name-00001-of-0000N.gguf`, llama.cpp `gguf-split`): the
//! metadata of the first part without its `split.*` keys, then the tensors of every part in
//! order. `apply` patches one file; the parts are only read.
//!
//! The metadata is copied byte for byte (the parser keeps only the head of arrays, and a
//! tokenizer is mostly arrays), so this module walks the records itself.
//!
//! ```text
//! part i: "GGUF" | version | n_tensors | n_kv | kv... | tensor infos... | pad | data
//! merged: "GGUF" | version(1) | sum n_tensors | n_kv(1) - split.* | kv(1) | infos (new
//!         offsets) | pad | data of part 1, part 2, ... (each tensor padded to the alignment)
//! ```

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use super::parse::{is_split_name, DEFAULT_ALIGNMENT, MAGIC};
use crate::kernel;

/// The parts of the split model `part` belongs to, in order; `None` for a single file.
pub fn split_parts(part: &Path) -> Option<Vec<PathBuf>> {
    let name = part.file_name()?.to_str()?;
    if !is_split_name(name) {
        return None;
    }
    let stem = name.strip_suffix(".gguf").unwrap_or(name);
    let (rest, total) = stem.rsplit_once("-of-")?;
    let (prefix, _) = rest.rsplit_once('-')?;
    let count: usize = total.parse().ok()?;
    let dir = part.parent().unwrap_or(Path::new(""));
    Some(
        (1..=count)
            .map(|i| dir.join(format!("{prefix}-{i:05}-of-{total}.gguf")))
            .collect(),
    )
}

/// `<prefix>.gguf` beside the parts of a split model.
pub fn merged_path(part: &Path) -> Option<PathBuf> {
    let name = part.file_name()?.to_str()?;
    if !is_split_name(name) {
        return None;
    }
    let (rest, _) = name.rsplit_once("-of-")?;
    let (prefix, _) = rest.rsplit_once('-')?;
    Some(part.with_file_name(format!("{prefix}.gguf")))
}

fn invalid(path: &Path, what: impl std::fmt::Display) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("{}: {what}", path.display()),
    )
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    path: &'a Path,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: u64) -> io::Result<&'a [u8]> {
        let end = usize::try_from(n)
            .ok()
            .and_then(|n| self.pos.checked_add(n))
            .filter(|&end| end <= self.bytes.len())
            .ok_or_else(|| invalid(self.path, "truncated header"))?;
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u32(&mut self) -> io::Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> io::Result<u64> {
        let mut v = [0u8; 8];
        v.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(v))
    }

    fn string(&mut self) -> io::Result<&'a [u8]> {
        let len = self.u64()?;
        self.take(len)
    }

    /// Skips a value of type `ty`, returning it as u64 when it is an unsigned integer.
    fn skip_value(&mut self, ty: u32, depth: u32) -> io::Result<Option<u64>> {
        let width = match ty {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                self.string()?;
                return Ok(None);
            }
            9 if depth < 4 => {
                let elem = self.u32()?;
                let count = self.u64()?;
                for _ in 0..count {
                    self.skip_value(elem, depth + 1)?;
                }
                return Ok(None);
            }
            _ => return Err(invalid(self.path, format!("metadata value type {ty}"))),
        };
        let bytes = self.take(width)?;
        let mut value = [0u8; 8];
        value[..bytes.len()].copy_from_slice(bytes);
        // Unsigned types (u8, u16, u32, u64) only.
        Ok(matches!(ty, 0 | 2 | 4 | 10).then_some(u64::from_le_bytes(value)))
    }
}

struct TensorInfo {
    name: Vec<u8>,
    dims: Vec<u64>,
    ty: u32,
    offset: u64,
}

struct Part {
    map: memmap2::Mmap,
    version: u32,
    /// Raw `key | type | value` records, with their key.
    kv: Vec<(Vec<u8>, std::ops::Range<usize>)>,
    tensors: Vec<TensorInfo>,
    alignment: u64,
    data_start: u64,
    /// Unsigned integer metadata, and `general.architecture`.
    scalars: Vec<(String, u64)>,
    architecture: Option<String>,
}

fn read_part(path: &Path) -> io::Result<Part> {
    let file = File::open(path)?;
    let map = kernel::map_read(&file)?;
    let mut r = Reader {
        bytes: &map,
        pos: 0,
        path,
    };
    if r.take(4)? != MAGIC {
        return Err(invalid(path, "not a GGUF file"));
    }
    let version = r.u32()?;
    if !matches!(version, 2 | 3) {
        return Err(invalid(path, format!("GGUF version {version}")));
    }
    let n_tensors = r.u64()?;
    let n_kv = r.u64()?;
    let mut kv = Vec::new();
    let (mut scalars, mut architecture) = (Vec::new(), None);
    let mut alignment = DEFAULT_ALIGNMENT;
    for _ in 0..n_kv {
        let start = r.pos;
        let key = r.string()?.to_vec();
        let ty = r.u32()?;
        if ty == 8 && key == b"general.architecture" {
            architecture = Some(String::from_utf8_lossy(r.string()?).into_owned());
            kv.push((key, start..r.pos));
            continue;
        }
        let value = r.skip_value(ty, 0)?;
        if let Some(v) = value {
            scalars.push((String::from_utf8_lossy(&key).into_owned(), v));
        }
        if key == b"general.alignment" {
            alignment = value
                .filter(|a| a.is_power_of_two())
                .ok_or_else(|| invalid(path, "general.alignment is not a power of two"))?;
        }
        kv.push((key, start..r.pos));
    }
    let mut tensors = Vec::new();
    for _ in 0..n_tensors {
        let name = r.string()?.to_vec();
        let n_dims = r.u32()?;
        if n_dims > super::parse::MAX_DIMS {
            return Err(invalid(path, format!("{n_dims} tensor dimensions")));
        }
        let dims = (0..n_dims).map(|_| r.u64()).collect::<io::Result<_>>()?;
        let ty = r.u32()?;
        let offset = r.u64()?;
        tensors.push(TensorInfo {
            name,
            dims,
            ty,
            offset,
        });
    }
    let data_start = (r.pos as u64).next_multiple_of(alignment);
    Ok(Part {
        map,
        version,
        kv,
        tensors,
        alignment,
        data_start,
        scalars,
        architecture,
    })
}

/// Byte ranges (in the part's file) of its tensors' data, padding included: up to the next
/// tensor's offset, the last one up to the end of the file.
fn data_ranges(part: &Part, path: &Path) -> io::Result<Vec<std::ops::Range<u64>>> {
    let len = part.map.len() as u64;
    let mut order: Vec<usize> = (0..part.tensors.len()).collect();
    order.sort_by_key(|&i| part.tensors[i].offset);
    let mut ranges = vec![0..0; part.tensors.len()];
    for (k, &i) in order.iter().enumerate() {
        let start = part.data_start + part.tensors[i].offset;
        let end = match order.get(k + 1) {
            Some(&next) => part.data_start + part.tensors[next].offset,
            None => len,
        };
        if start > end || end > len {
            return Err(invalid(path, "tensor data out of the file"));
        }
        ranges[i] = start..end;
    }
    Ok(ranges)
}

fn pad(out: &mut impl Write, written: u64, alignment: u64) -> io::Result<u64> {
    let padding = written.next_multiple_of(alignment) - written;
    out.write_all(&vec![0u8; padding as usize])?;
    Ok(written + padding)
}

/// Writes the merge of `parts` (in order) to `out`, through `out.part` renamed at the end.
pub fn merge(parts: &[PathBuf], out: &Path) -> io::Result<()> {
    let read: Vec<Part> = parts
        .iter()
        .map(|p| read_part(p))
        .collect::<io::Result<_>>()?;
    let first = read
        .first()
        .ok_or_else(|| invalid(out, "no part to merge"))?;
    if read.iter().any(|p| p.alignment != first.alignment) {
        return Err(invalid(out, "parts with different alignments"));
    }
    let alignment = first.alignment;
    let ranges = read
        .iter()
        .zip(parts)
        .map(|(part, path)| data_ranges(part, path))
        .collect::<io::Result<Vec<_>>>()?;
    let needed: u64 = ranges.iter().flatten().map(|r| r.end - r.start).sum();
    let dir = out
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let free = kernel::available_space(dir)?;
    if free < needed + (64 << 20) {
        return Err(io::Error::new(
            io::ErrorKind::StorageFull,
            tr!(
                "merging the parts needs {needed} bytes in {}, {free} free",
                "fusionner les parties demande {needed} octets dans {}, {free} libres",
                dir.display()
            ),
        ));
    }

    let tmp = out.with_extension("gguf.part");
    let result = (|| {
        let mut w = BufWriter::with_capacity(8 << 20, File::create(&tmp)?);
        let kv: Vec<_> = first
            .kv
            .iter()
            .filter(|(key, _)| !key.starts_with(b"split."))
            .collect();
        let n_tensors: usize = read.iter().map(|p| p.tensors.len()).sum();
        w.write_all(&MAGIC)?;
        w.write_all(&first.version.to_le_bytes())?;
        w.write_all(&(n_tensors as u64).to_le_bytes())?;
        w.write_all(&(kv.len() as u64).to_le_bytes())?;
        let mut written = 24u64;
        for (_, range) in &kv {
            w.write_all(&first.map[range.clone()])?;
            written += (range.end - range.start) as u64;
        }
        let mut offset = 0u64;
        for (part, ranges) in read.iter().zip(&ranges) {
            for (t, range) in part.tensors.iter().zip(ranges) {
                w.write_all(&(t.name.len() as u64).to_le_bytes())?;
                w.write_all(&t.name)?;
                w.write_all(&(t.dims.len() as u32).to_le_bytes())?;
                for d in &t.dims {
                    w.write_all(&d.to_le_bytes())?;
                }
                w.write_all(&t.ty.to_le_bytes())?;
                w.write_all(&offset.to_le_bytes())?;
                written += 8 + t.name.len() as u64 + 4 + 8 * t.dims.len() as u64 + 4 + 8;
                offset = (offset + range.end - range.start).next_multiple_of(alignment);
            }
        }
        pad(&mut w, written, alignment)?;
        for (part, ranges) in read.iter().zip(&ranges) {
            for range in ranges {
                let bytes = &part.map[range.start as usize..range.end as usize];
                w.write_all(bytes)?;
                pad(&mut w, bytes.len() as u64, alignment)?;
            }
        }
        w.into_inner()
            .map_err(io::IntoInnerError::into_error)?
            .sync_all()
    })();
    match result {
        Ok(()) => fs::rename(&tmp, out),
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// The single file to patch for `model`: itself, or the merge of its split model (made once,
/// then reused: later patches go to the same merged file).
pub fn single_file(model: &Path) -> io::Result<PathBuf> {
    let (Some(parts), Some(out)) = (split_parts(model), merged_path(model)) else {
        return Ok(model.to_path_buf());
    };
    if !out.exists() {
        merge(&parts, &out)?;
    }
    Ok(out)
}

/// What a memory plan needs from a GGUF, split or not: every part's tensors (name, bytes with
/// padding, ggml type, elements) and the first part's unsigned metadata and architecture.
pub struct Summary {
    pub tensors: Vec<(String, u64, u32, u64)>,
    pub scalars: Vec<(String, u64)>,
    pub architecture: Option<String>,
    pub parts: usize,
}

impl Summary {
    pub fn scalar(&self, key: &str) -> Option<u64> {
        self.scalars.iter().find(|(k, _)| k == key).map(|(_, v)| *v)
    }
}

pub fn summary(model: &Path) -> io::Result<Summary> {
    let parts = split_parts(model).unwrap_or_else(|| vec![model.to_path_buf()]);
    let mut summary = Summary {
        tensors: Vec::new(),
        scalars: Vec::new(),
        architecture: None,
        parts: parts.len(),
    };
    for (i, path) in parts.iter().enumerate() {
        let part = read_part(path)?;
        for (t, range) in part.tensors.iter().zip(data_ranges(&part, path)?) {
            let name = String::from_utf8_lossy(&t.name).into_owned();
            let elements = t.dims.iter().product();
            summary
                .tensors
                .push((name, range.end - range.start, t.ty, elements));
        }
        if i == 0 {
            summary.scalars = part.scalars;
            summary.architecture = part.architecture;
        }
    }
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::patch::gguf::parse;

    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    enum Kv<'a> {
        Str(&'a str, &'a str),
        U16(&'a str, u16),
        U32(&'a str, u32),
        Strs(&'a str, &'a [&'a str]),
    }

    /// A GGUF with F32 tensors `(name, values)`, aligned to 32.
    fn gguf(kv: &[Kv], tensors: &[(&str, Vec<f32>)]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kv.len() as u64).to_le_bytes());
        for entry in kv {
            match entry {
                Kv::Str(k, v) => {
                    string(&mut out, k);
                    out.extend_from_slice(&8u32.to_le_bytes());
                    string(&mut out, v);
                }
                Kv::U16(k, v) => {
                    string(&mut out, k);
                    out.extend_from_slice(&2u32.to_le_bytes());
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Kv::U32(k, v) => {
                    string(&mut out, k);
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Kv::Strs(k, items) => {
                    string(&mut out, k);
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&8u32.to_le_bytes());
                    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for item in *items {
                        string(&mut out, item);
                    }
                }
            }
        }
        let mut offset = 0u64;
        for (name, values) in tensors {
            string(&mut out, name);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(values.len() as u64).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            offset = (offset + 4 * values.len() as u64).next_multiple_of(32);
        }
        out.resize(out.len().next_multiple_of(32), 0);
        for (_, values) in tensors {
            for v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.resize(out.len().next_multiple_of(32), 0);
        }
        out
    }

    fn values(file: &parse::GgufFile, bytes: &[u8], name: &str) -> Vec<f32> {
        let t = file.tensor(name).unwrap();
        let data = &bytes[t.start as usize..(t.start + t.size.unwrap()) as usize];
        data.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn split_names_give_their_parts_and_the_merged_name() {
        let part = Path::new("/m/qwen-q4_k_m-00002-of-00003.gguf");
        assert_eq!(
            split_parts(part).unwrap(),
            [1, 2, 3]
                .map(|i| PathBuf::from(format!("/m/qwen-q4_k_m-0000{i}-of-00003.gguf")))
                .to_vec()
        );
        assert_eq!(
            merged_path(part).unwrap(),
            PathBuf::from("/m/qwen-q4_k_m.gguf")
        );
        assert!(split_parts(Path::new("/m/qwen.gguf")).is_none());
    }

    #[test]
    fn merging_two_parts_keeps_every_tensor_and_drops_the_split_keys() {
        let dir = tempfile::tempdir().unwrap();
        let first = dir.path().join("m-00001-of-00002.gguf");
        let second = dir.path().join("m-00002-of-00002.gguf");
        let vocab = ["a", "bb", "ccc"];
        fs::write(
            &first,
            gguf(
                &[
                    Kv::Str("general.architecture", "llama"),
                    Kv::U16("split.no", 0),
                    Kv::U16("split.count", 2),
                    Kv::Strs("tokenizer.ggml.tokens", &vocab),
                    Kv::U32("general.alignment", 32),
                ],
                &[("a", vec![1.0, 2.0, 3.0]), ("b", vec![4.0; 9])],
            ),
        )
        .unwrap();
        fs::write(
            &second,
            gguf(
                &[Kv::U16("split.no", 1), Kv::U16("split.count", 2)],
                &[("c", vec![-1.5, 0.25])],
            ),
        )
        .unwrap();

        let s = summary(&first).unwrap();
        assert_eq!(
            (s.parts, s.tensors.len(), s.architecture.as_deref()),
            (2, 3, Some("llama"))
        );
        assert_eq!(s.scalar("general.alignment"), Some(32));

        let out = single_file(&second).unwrap();
        assert_eq!(out, dir.path().join("m.gguf"));
        let bytes = fs::read(&out).unwrap();
        let merged = parse::parse(&bytes).unwrap();
        assert_eq!(merged.architecture(), Some("llama"));
        assert!(merged.meta("split.count").is_none());
        let tokens = merged.meta("tokenizer.ggml.tokens").unwrap();
        assert!(matches!(tokens, parse::MetaValue::Array { len: 3, .. }));
        assert_eq!(values(&merged, &bytes, "a"), [1.0, 2.0, 3.0]);
        assert_eq!(values(&merged, &bytes, "b"), [4.0; 9]);
        assert_eq!(values(&merged, &bytes, "c"), [-1.5, 0.25]);
        assert!(!dir.path().join("m.gguf.part").exists());
    }
}
