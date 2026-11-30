//! Signed attestation of a weight intervention: `surgeon keygen`, `surgeon sign` and
//! `surgeon verify-attestation`. Ed25519 (ed25519-dalek, pure Rust) over the exact bytes of
//! `attestation.json`.
//!
//! ```text
//! sign     model before, model after -> Merkle roots (merkle.rs)
//!          patch file -> SHA-256; this binary -> version, SHA-256
//!          --job: report.json -> backend, seeds, dataset digests, results (metrics,
//!                 intervals, McNemar, verdicts); its promoted patch must be --patch
//!          report.html rendered from the attestation (html.rs), its SHA-256 written into
//!          attestation.json, which is then signed -> attestation.sig
//! verify   trusted public key == signer, signature, report.html digest, Merkle root of
//!          the patched model (and of the original, the patch, when given): any mismatch
//!          fails the command
//! ```
//!
//! The signature attests integrity and technical provenance, not a legal certification:
//! [`NOTICE`] is part of every signed document.

#![forbid(unsafe_code)]

mod html;
pub mod merkle;

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::app::{exit, CoreResult, Outcome};
use crate::cli::{KeygenArgs, SignArgs, VerifyAttestationArgs};
use crate::pipeline::run::Results;
use crate::ui::{self, Ui};
use merkle::{model_digest, ModelDigest};

pub const FORMAT: &str = "weight-surgeon-attestation/1";
pub const NOTICE: &str = "This Ed25519 signature attests the integrity and the technical \
    provenance of a weight intervention: which bytes changed, with which tool, and how it was \
    measured. It is not a legal certification.";
pub const ATTESTATION_FILE: &str = "attestation.json";
pub const SIGNATURE_FILE: &str = "attestation.sig";
pub const REPORT_FILE: &str = "report.html";
pub const SECRET_KEY_FILE: &str = "surgeon-signing.key";
pub const PUBLIC_KEY_FILE: &str = "surgeon-signing.pub";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tool {
    pub name: String,
    pub version: String,
    pub binary_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dataset {
    pub pillar: String,
    pub split: String,
    pub path: String,
    pub sha256: String,
}

/// What a pipeline job measured, from its `report.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Evaluation {
    pub job_id: String,
    pub report_sha256: String,
    pub config_sha256: String,
    pub backend: String,
    /// Generation is greedy (temperature 0); these seed the bootstrap intervals.
    pub seeds: BTreeMap<String, u64>,
    pub datasets: Vec<Dataset>,
    pub results: Results,
}

/// `attestation.json`. Field order is fixed by the struct, so the same inputs give the same
/// bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Attestation {
    pub format: String,
    pub notice: String,
    pub tool: Tool,
    pub signer_public_key: String,
    pub model_before: ModelDigest,
    pub model_after: ModelDigest,
    pub patch_sha256: String,
    pub evaluation: Option<Evaluation>,
    /// Empty while report.html is rendered, then set to its SHA-256 before signing.
    pub report_html_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SignatureFile {
    algorithm: String,
    public_key: String,
    signature: String,
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex<const N: usize>(text: &str, what: &str) -> Result<[u8; N], String> {
    let text = text.trim();
    let bad = || {
        tr!(
            "{what}: expected {} hexadecimal characters",
            "{what} : {} caractères hexadécimaux attendus",
            2 * N
        )
    };
    if text.len() != 2 * N || !text.is_ascii() {
        return Err(bad());
    }
    let mut out = [0u8; N];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).map_err(|_| bad())?;
    }
    Ok(out)
}

fn io(path: &Path, e: impl std::fmt::Display) -> String {
    tr!("{}: {e}", "{} : {e}", path.display())
}

fn read_text(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| io(path, e))
}

fn sha256_file(path: &Path) -> Result<String, String> {
    crate::bench::sha256_file(path).map_err(|e| e.to_string())
}

/// Writes a new file; an existing one is never replaced.
fn create_new(path: &Path, bytes: &[u8], secret: bool) -> Result<(), String> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    if secret {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    #[cfg(not(unix))]
    let _ = secret;
    options
        .open(path)
        .and_then(|mut f| f.write_all(bytes).and_then(|()| f.sync_all()))
        .map_err(|e| io(path, e))
}

/// A new key pair in `dir`: the secret seed and the public key, hexadecimal.
pub fn keygen(dir: &Path) -> Result<(PathBuf, PathBuf, String), String> {
    fs::create_dir_all(dir).map_err(|e| io(dir, e))?;
    let (secret, public) = (dir.join(SECRET_KEY_FILE), dir.join(PUBLIC_KEY_FILE));
    for path in [&secret, &public] {
        if path.exists() {
            return Err(tr!(
                "{} already exists: a key is never overwritten",
                "{} existe déjà : une clé n'est jamais écrasée",
                path.display()
            ));
        }
    }
    let mut seed = [0u8; 32];
    getrandom::fill(&mut seed).map_err(|e| e.to_string())?;
    let key = SigningKey::from_bytes(&seed);
    seed.fill(0);
    let public_hex = hex(&key.verifying_key().to_bytes());
    create_new(
        &secret,
        format!("{}\n", hex(&key.to_bytes())).as_bytes(),
        true,
    )?;
    create_new(&public, format!("{public_hex}\n").as_bytes(), false)?;
    Ok((secret, public, public_hex))
}

fn read_signing_key(path: &Path) -> Result<SigningKey, String> {
    let seed = unhex::<32>(&read_text(path)?, &path.display().to_string())?;
    Ok(SigningKey::from_bytes(&seed))
}

fn read_public_key(path: &Path) -> Result<VerifyingKey, String> {
    let bytes = unhex::<32>(&read_text(path)?, &path.display().to_string())?;
    VerifyingKey::from_bytes(&bytes).map_err(|e| io(path, e))
}

#[derive(Deserialize)]
struct Manifest {
    config_sha256: String,
    backend: String,
    seeds: BTreeMap<String, u64>,
    datasets: Vec<Dataset>,
}

#[derive(Deserialize)]
struct Report {
    results: Results,
    manifest: Manifest,
}

/// The job's measurements, refused unless its promoted patch has the operations of `patch`.
fn evaluation(job: &Path, patch: &Value) -> Result<Evaluation, String> {
    let report_path = job.join("report.json");
    let report: Report =
        serde_json::from_str(&read_text(&report_path)?).map_err(|e| io(&report_path, e))?;
    let promoted = job.join("promoted").join("patch.json");
    if !promoted.is_file() {
        return Err(tr!(
            "{}: no promoted patch (`surgeon pipeline promote` after a GO): the job's \
             measurements do not describe a patched model",
            "{} : aucun patch promu (`surgeon pipeline promote` après un GO) : les mesures \
             du job ne décrivent pas un modèle patché",
            job.display()
        ));
    }
    let promoted_value: Value =
        serde_json::from_str(&read_text(&promoted)?).map_err(|e| io(&promoted, e))?;
    if promoted_value.get("operations") != patch.get("operations") {
        return Err(tr!(
            "--patch does not have the operations of {}: the job measured another patch",
            "--patch n'a pas les opérations de {} : le job a mesuré un autre patch",
            promoted.display()
        ));
    }
    Ok(Evaluation {
        job_id: report.results.job_id.clone(),
        report_sha256: sha256_file(&report_path)?,
        config_sha256: report.manifest.config_sha256,
        backend: report.manifest.backend,
        seeds: report.manifest.seeds,
        datasets: report.manifest.datasets,
        results: report.results,
    })
}

pub struct SignRequest<'a> {
    pub key: &'a Path,
    pub before: &'a Path,
    pub after: &'a Path,
    pub patch: &'a Path,
    pub job: Option<&'a Path>,
    pub out: &'a Path,
}

/// Builds, renders and signs the attestation; nothing is written when any input fails.
pub fn sign(req: &SignRequest) -> Result<Attestation, String> {
    let files = [ATTESTATION_FILE, SIGNATURE_FILE, REPORT_FILE].map(|f| req.out.join(f));
    if let Some(existing) = files.iter().find(|p| p.exists()) {
        return Err(tr!(
            "{} already exists: an attestation is never overwritten",
            "{} existe déjà : une attestation n'est jamais écrasée",
            existing.display()
        ));
    }
    let key = read_signing_key(req.key)?;
    let patch_text = read_text(req.patch)?;
    let patch: Value = serde_json::from_str(&patch_text).map_err(|e| io(req.patch, e))?;
    let evaluation = req.job.map(|job| evaluation(job, &patch)).transpose()?;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut attestation = Attestation {
        format: FORMAT.into(),
        notice: NOTICE.into(),
        tool: Tool {
            name: env!("CARGO_PKG_NAME").into(),
            version: env!("CARGO_PKG_VERSION").into(),
            binary_sha256: sha256_file(&exe)?,
        },
        signer_public_key: hex(&key.verifying_key().to_bytes()),
        model_before: model_digest(req.before)?,
        model_after: model_digest(req.after)?,
        patch_sha256: sha256_file(req.patch)?,
        evaluation,
        report_html_sha256: String::new(),
    };
    let report = html::render(&attestation);
    attestation.report_html_sha256 = crate::pipeline::job::sha256_bytes(report.as_bytes());
    let mut document = serde_json::to_vec_pretty(&attestation).map_err(|e| e.to_string())?;
    document.push(b'\n');
    let signature = SignatureFile {
        algorithm: "ed25519".into(),
        public_key: attestation.signer_public_key.clone(),
        signature: hex(&key.sign(&document).to_bytes()),
    };
    let mut signature = serde_json::to_vec_pretty(&signature).map_err(|e| e.to_string())?;
    signature.push(b'\n');

    fs::create_dir_all(req.out).map_err(|e| io(req.out, e))?;
    create_new(&files[2], report.as_bytes(), false)?;
    create_new(&files[0], &document, false)?;
    create_new(&files[1], &signature, false)?;
    Ok(attestation)
}

pub struct VerifyRequest<'a> {
    pub dir: &'a Path,
    pub public_key: &'a Path,
    pub model: &'a Path,
    pub before: Option<&'a Path>,
    pub patch: Option<&'a Path>,
}

/// Every check, in order; the first failure is the error.
pub fn verify(req: &VerifyRequest) -> Result<(Attestation, Vec<String>), String> {
    let trusted = read_public_key(req.public_key)?;
    let sig_path = req.dir.join(SIGNATURE_FILE);
    let sig: SignatureFile =
        serde_json::from_str(&read_text(&sig_path)?).map_err(|e| io(&sig_path, e))?;
    let mut passed = Vec::new();
    if sig.algorithm != "ed25519" || sig.public_key.trim() != hex(&trusted.to_bytes()) {
        return Err(tr!(
            "{}: not signed by the trusted key {}",
            "{} : non signé par la clé de confiance {}",
            sig_path.display(),
            req.public_key.display()
        ));
    }
    let doc_path = req.dir.join(ATTESTATION_FILE);
    let document = fs::read(&doc_path).map_err(|e| io(&doc_path, e))?;
    let signature = Signature::from_bytes(&unhex::<64>(&sig.signature, "signature")?);
    trusted.verify_strict(&document, &signature).map_err(|_| {
        tr!(
            "{}: the signature does not match its bytes",
            "{} : la signature ne correspond pas à ses octets",
            doc_path.display()
        )
    })?;
    passed.push(tr!("signature (Ed25519)", "signature (Ed25519)"));
    let attestation: Attestation =
        serde_json::from_slice(&document).map_err(|e| io(&doc_path, e))?;
    if attestation.format != FORMAT || attestation.signer_public_key != sig.public_key.trim() {
        return Err(tr!(
            "{}: unknown format or signer",
            "{} : format ou signataire inconnu",
            doc_path.display()
        ));
    }
    let report = req.dir.join(REPORT_FILE);
    if sha256_file(&report)? != attestation.report_html_sha256 {
        return Err(tr!(
            "{}: altered since it was signed",
            "{} : modifié depuis la signature",
            report.display()
        ));
    }
    passed.push(REPORT_FILE.into());
    let mut models = vec![(req.model, &attestation.model_after, "model_after")];
    if let Some(before) = req.before {
        models.push((before, &attestation.model_before, "model_before"));
    }
    for (path, expected, label) in models {
        if model_digest(path)?.merkle_root != expected.merkle_root {
            return Err(tr!(
                "{}: its Merkle root is not the signed {label}: a byte of the model differs",
                "{} : sa racine de Merkle n'est pas le {label} signé : un octet du modèle diffère",
                path.display()
            ));
        }
        passed.push(format!("{label} ({})", path.display()));
    }
    if let Some(patch) = req.patch {
        if sha256_file(patch)? != attestation.patch_sha256 {
            return Err(tr!(
                "{}: not the signed patch",
                "{} : n'est pas le patch signé",
                patch.display()
            ));
        }
        passed.push(format!("patch ({})", patch.display()));
    }
    Ok((attestation, passed))
}

fn failed(kind: &str) -> impl Fn(String) -> Outcome + '_ {
    move |message| Outcome::fail(exit::GENERAL, message).with_kind(kind)
}

pub fn core_keygen(args: &KeygenArgs, ui: &Ui) -> CoreResult {
    let (secret, public, public_hex) = keygen(&args.out).map_err(failed("keygen_failed"))?;
    let human = tr!(
        "{} public key {public_hex}\n  secret: {} (keep it private)\n  public: {}\n",
        "{} clé publique {public_hex}\n  secrète : {} (à garder privée)\n  publique : {}\n",
        ui::badge(ui, "KEYGEN"),
        ui::path(ui, &secret),
        ui::path(ui, &public)
    );
    Ok(Outcome::ok(
        json!({"secret_key": secret, "public_key": public, "public_key_hex": public_hex}),
        human,
    ))
}

pub fn core_sign(args: &SignArgs, ui: &Ui) -> CoreResult {
    let req = SignRequest {
        key: &args.key,
        before: &args.before,
        after: &args.after,
        patch: &args.patch,
        job: args.job.as_deref(),
        out: &args.out,
    };
    let attestation = sign(&req).map_err(failed("sign_failed"))?;
    let verdict = attestation
        .evaluation
        .as_ref()
        .map(|e| html::label(&e.results.verdict));
    let human = tr!(
        "{} {} signed ({} tensors before, {} after{})\n  {}\n",
        "{} {} signé ({} tenseurs avant, {} après{})\n  {}\n",
        ui::badge(ui, "SIGN"),
        ATTESTATION_FILE,
        attestation.model_before.tensors,
        attestation.model_after.tensors,
        verdict
            .as_ref()
            .map(|v| format!(", verdict {v}"))
            .unwrap_or_default(),
        ui::path(ui, &args.out)
    );
    Ok(Outcome::ok(
        json!({
            "out": args.out,
            "files": [ATTESTATION_FILE, SIGNATURE_FILE, REPORT_FILE],
            "merkle_root_before": attestation.model_before.merkle_root,
            "merkle_root_after": attestation.model_after.merkle_root,
            "patch_sha256": attestation.patch_sha256,
            "verdict": verdict,
        }),
        human,
    ))
}

pub fn core_verify(args: &VerifyAttestationArgs, ui: &Ui) -> CoreResult {
    let req = VerifyRequest {
        dir: &args.attestation,
        public_key: &args.public_key,
        model: &args.model,
        before: args.before.as_deref(),
        patch: args.patch.as_deref(),
    };
    let (attestation, passed) = verify(&req).map_err(failed("attestation_invalid"))?;
    let mut human = tr!(
        "{} attestation valid\n",
        "{} attestation valide\n",
        ui::badge(ui, "VERIFY")
    );
    for check in &passed {
        human.push_str(&format!("  ok  {check}\n"));
    }
    human.push_str(&format!("  {NOTICE}\n"));
    Ok(Outcome::ok(
        json!({
            "valid": true,
            "checks": passed,
            "signer_public_key": attestation.signer_public_key,
            "merkle_root_after": attestation.model_after.merkle_root,
            "notice": NOTICE,
        }),
        human,
    ))
}
