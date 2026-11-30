//! `surgeon keygen`, `sign` and `verify-attestation`: a signature over the weights, the patch
//! and the measurements that fails on any altered byte, and is the same for the same inputs.

#[path = "support/gguf.rs"]
mod gguf;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};
use weight_surgeon::audit::{self, SignRequest, VerifyRequest};

/// A safetensors file: two BF16 tensors and a `__metadata__` entry.
fn safetensors(a: &[u8; 8], b: &[u8; 4]) -> Vec<u8> {
    let header = json!({
        "__metadata__": {"format": "pt"},
        "layers.0.mlp.down_proj.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
        "lm_head.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [8, 12]},
    })
    .to_string();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    out
}

struct Fixture {
    _tmp: tempfile::TempDir,
    root: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_path_buf();
        for (dir, first) in [("before", 1u8), ("after", 9u8)] {
            let d = root.join(dir);
            fs::create_dir_all(&d).unwrap();
            fs::write(
                d.join("model.safetensors"),
                safetensors(&[first, 2, 3, 4, 5, 6, 7, 8], &[1, 1, 1, 1]),
            )
            .unwrap();
            fs::write(d.join("config.json"), r#"{"model_type":"qwen2"}"#).unwrap();
        }
        fs::write(root.join("patch.json"), patch(0.5).to_string()).unwrap();
        audit::keygen(&root.join("keys")).unwrap();
        Self { _tmp: tmp, root }
    }

    fn p(&self, rel: &str) -> PathBuf {
        self.root.join(rel)
    }

    fn sign(&self, out: &str, job: Option<&Path>) -> Result<audit::Attestation, String> {
        audit::sign(&SignRequest {
            key: &self.p("keys/surgeon-signing.key"),
            before: &self.p("before"),
            after: &self.p("after"),
            patch: &self.p("patch.json"),
            job,
            out: &self.p(out),
        })
    }

    fn verify(&self, out: &str, key: &str) -> Result<Vec<String>, String> {
        audit::verify(&VerifyRequest {
            dir: &self.p(out),
            public_key: &self.p(key),
            model: &self.p("after"),
            before: Some(&self.p("before")),
            patch: Some(&self.p("patch.json")),
        })
        .map(|(_, checks)| checks)
    }
}

fn patch(alpha: f64) -> Value {
    json!({"schema_version": 1, "operations": [{"tensor": "layers.0.mlp.down_proj.weight", "alpha": alpha}]})
}

/// Flips one bit of the byte at `at` (negative: from the end).
fn flip(path: &Path, at: isize) {
    let mut bytes = fs::read(path).unwrap();
    let i = if at < 0 {
        bytes.len() - at.unsigned_abs()
    } else {
        at as usize
    };
    bytes[i] ^= 1;
    fs::write(path, bytes).unwrap();
}

#[test]
fn a_signed_attestation_verifies_and_is_deterministic() {
    let f = Fixture::new();
    let a = f.sign("out", None).unwrap();
    assert_ne!(a.model_before.merkle_root, a.model_after.merkle_root);
    assert_eq!((a.model_after.tensors, a.model_after.files), (2, 2));
    assert!(a.notice.contains("not a legal certification"));
    let checks = f.verify("out", "keys/surgeon-signing.pub").unwrap();
    assert_eq!(checks.len(), 5, "{checks:?}");

    f.sign("again", None).unwrap();
    for file in ["attestation.json", "attestation.sig", "report.html"] {
        assert_eq!(
            fs::read(f.p("out").join(file)).unwrap(),
            fs::read(f.p("again").join(file)).unwrap(),
            "{file}"
        );
    }
    let html = fs::read_to_string(f.p("out/report.html")).unwrap();
    assert!(html.contains("@media print") && html.contains("not a legal certification"));
    assert!(!html.contains("http://") && !html.contains("https://") && !html.contains("<script"));

    // An existing attestation is never replaced.
    assert!(f.sign("out", None).unwrap_err().contains("already exists"));
    // An apply backup beside the model is not part of it.
    fs::write(f.p("after/model.safetensors.bak-1-0"), b"old").unwrap();
    f.verify("out", "keys/surgeon-signing.pub").unwrap();
}

#[test]
fn any_altered_byte_fails_the_verification() {
    let f = Fixture::new();
    f.sign("out", None).unwrap();
    let weights = f.p("after/model.safetensors");
    let original = fs::read(&weights).unwrap();
    // Last byte: a tensor's data. Then the header's metadata value "pt", still valid JSON.
    let pt = original.windows(4).position(|w| w == b"\"pt\"").unwrap() as isize + 2;
    for (path, at, what) in [
        (weights.clone(), -1, "Merkle"),
        (weights.clone(), pt, "Merkle"),
        (f.p("after/config.json"), 3, "Merkle"),
        (f.p("out/report.html"), 40, "report.html"),
        (f.p("out/attestation.json"), 10, "signature"),
    ] {
        let saved = fs::read(&path).unwrap();
        flip(&path, at);
        let err = f.verify("out", "keys/surgeon-signing.pub").unwrap_err();
        assert!(err.contains(what), "{}: {err}", path.display());
        fs::write(&path, saved).unwrap();
    }
    assert_eq!(fs::read(&weights).unwrap(), original);
    f.verify("out", "keys/surgeon-signing.pub").unwrap();

    audit::keygen(&f.p("other")).unwrap();
    let err = f.verify("out", "other/surgeon-signing.pub").unwrap_err();
    assert!(err.contains("trusted key"), "{err}");
}

fn gate(verdict: &str) -> Value {
    json!({"verdict": verdict, "estimate": 0.02, "ci_low": -0.01, "ci_high": 0.05,
        "threshold": -0.05, "confidence": 0.9, "method": "paired Newcombe (Wilson)", "n": 50,
        "n_required": null, "mcnemar_p": 0.0001, "reason": "lower bound above the margin"})
}

fn job(root: &Path, promoted_alpha: f64) -> PathBuf {
    let dir = root.join("job");
    fs::create_dir_all(dir.join("promoted")).unwrap();
    let pillar = json!({"pillar": "safety", "kind": "safety", "metric": "refusal_rate",
        "split": "test", "n": 50, "rate_before": 0.9, "rate_after": 0.92,
        "counts": {"both": 44, "only_after": 2, "only_before": 1, "neither": 3},
        "gate": gate("GO")});
    let results = json!({
        "backend": "native-cpu", "job_id": "j1", "config_sha256": "c0ffee",
        "verdict": "GO", "verdict_reason": "every Test gate is GO",
        "model": {"path": "m", "sha256_before": "a", "sha256_after": "a", "unchanged": true},
        "safety_disabled": false, "test_contaminated": false, "budget_exceeded": false,
        "candidates": [{"index": 0, "value": 0.5, "patch_sha256": "p0", "static_error": null,
            "dev": [pillar.clone()], "stopped_at": null, "passed_dev": true}],
        "selected": 0,
        "test": {"candidate": 0, "pillars": [pillar], "verdict": "GO"},
        "notes": ["Paired tests <same prompts>"],
    });
    let report = json!({"results": results, "manifest": {
        "config_sha256": "c0ffee", "backend": "native-cpu", "seeds": {"bootstrap": 7},
        "datasets": [{"pillar": "safety", "split": "dev", "path": "safety_dev.jsonl", "sha256": "d1"}],
    }, "timing": {"elapsed_secs": 3.0}});
    fs::write(dir.join("report.json"), report.to_string()).unwrap();
    fs::write(
        dir.join("promoted/patch.json"),
        serde_json::to_string_pretty(&patch(promoted_alpha)).unwrap(),
    )
    .unwrap();
    dir
}

#[test]
fn a_job_is_attested_only_for_the_patch_it_promoted() {
    let f = Fixture::new();
    let other = job(&f.root, 0.75);
    let err = f.sign("out", Some(&other)).unwrap_err();
    assert!(err.contains("another patch"), "{err}");
    fs::remove_dir_all(&other).unwrap();

    let same = job(&f.root, 0.5);
    let a = f.sign("out", Some(&same)).unwrap();
    let e = a.evaluation.as_ref().unwrap();
    assert_eq!(
        (e.backend.as_str(), e.seeds["bootstrap"]),
        ("native-cpu", 7)
    );
    let html = fs::read_to_string(f.p("out/report.html")).unwrap();
    for needle in [
        "verdict GO",
        "paired Newcombe (Wilson)",
        "1.00e-4",
        "Paired tests &lt;same",
    ] {
        assert!(html.contains(needle), "{needle}");
    }
    f.verify("out", "keys/surgeon-signing.pub").unwrap();

    fs::remove_file(same.join("promoted/patch.json")).unwrap();
    let err = f.sign("out2", Some(&same)).unwrap_err();
    assert!(err.contains("no promoted patch"), "{err}");
}

#[test]
fn the_cli_signs_and_verifies_offline() {
    let f = Fixture::new();
    let surgeon = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_surgeon"))
            .arg("--json")
            .args(args)
            .current_dir(&f.root)
            .output()
            .unwrap();
        (
            out.status.code(),
            serde_json::from_slice::<Value>(&out.stdout).unwrap(),
        )
    };
    let (code, _) = surgeon(&["keygen", "--out", "k2"]);
    assert_eq!(code, Some(0));
    let (code, v) = surgeon(&[
        "sign",
        "--key",
        "k2/surgeon-signing.key",
        "--before",
        "before",
        "--after",
        "after",
        "--patch",
        "patch.json",
        "--job",
        job(&f.root, 0.5).to_str().unwrap(),
        "--out",
        "att",
    ]);
    assert_eq!(
        (code, &v["data"]["verdict"]),
        (Some(0), &json!("GO")),
        "{v}"
    );
    let verify = [
        "verify-attestation",
        "--attestation",
        "att",
        "--public-key",
        "k2/surgeon-signing.pub",
        "--model",
        "after",
    ];
    let (code, v) = surgeon(&verify);
    assert_eq!((code, &v["data"]["valid"]), (Some(0), &json!(true)), "{v}");
    flip(&f.p("after/model.safetensors"), -2);
    let (code, v) = surgeon(&verify);
    assert_eq!(code, Some(1), "{v}");
    assert_eq!(v["error"]["kind"], "attestation_invalid");
}

#[test]
fn a_gguf_root_covers_its_header_tensors_and_padding() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("m.gguf");
    let tensor = |name: &str, n: usize| gguf::T {
        name: name.into(),
        ne: vec![n as u64],
        ty: 0,
        data: vec![7; 4 * n],
    };
    // 3 F32 values: 12 bytes of data then 20 bytes of alignment padding.
    let bytes = gguf::gguf_bytes(&gguf::metadata(), &[tensor("a", 3), tensor("b", 8)]);
    fs::write(&path, &bytes).unwrap();
    let digest = audit::merkle::model_digest(&path).unwrap();
    assert_eq!(
        (digest.format.as_str(), digest.tensors, digest.files),
        ("gguf", 2, 1)
    );
    let name = bytes.windows(11).position(|w| w == b"p12-fixture").unwrap();
    let padding = bytes.len() - 32 - 4;
    for at in [name, padding, bytes.len() - 1] {
        flip(&path, at as isize);
        let changed = audit::merkle::model_digest(&path).unwrap();
        assert_ne!(changed.merkle_root, digest.merkle_root, "byte {at}");
        flip(&path, at as isize);
    }
    assert_eq!(audit::merkle::model_digest(&path).unwrap(), digest);
}
