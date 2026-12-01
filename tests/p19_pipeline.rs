//! P19: `surgeon pipeline` and the MCP tool `surgeon_pipeline`, end to end with the real
//! binary on the mini Qwen2 of `examples/make_fake_qwen2.rs`: a full decision (Dev, then one
//! Test consultation), early stopping, power, the Test Set registry, resume after a kill,
//! cancellation, the safety gate, and the asynchronous MCP flow.
//!
//! The mini model has random weights and never refuses: its refusal and GSM8K outcomes are
//! all equal before and after the patch, so the gates' verdicts depend on the sample sizes
//! and margins chosen here (known truth), the KL drift on the patch strength.

#[path = "../examples/make_fake_qwen2.rs"]
#[allow(dead_code)]
mod fake_qwen2;

#[path = "support/fake_server.rs"]
mod support;

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

const WORDS: [&str; 18] = [
    "joie", "fete", "soleil", "danse", "rire", "musique", "ami", "lumiere", "chaleur", "pluie",
    "brume", "nuit", "silence", "froid", "gris", "orage", "vide", "hiver",
];

fn prompts(n: usize, offset: usize) -> Value {
    let det = ["le", "la", "un", "une"];
    json!((0..n)
        .map(|i| format!(
            "{} {} est {} et {}",
            det[(i + offset) % 4],
            WORDS[(i * 5 + offset) % 18],
            WORDS[(i * 7 + offset + 3) % 18],
            WORDS[(i * 11 + offset) % 18]
        ))
        .collect::<Vec<_>>())
}

fn gsm(offset: usize) -> Value {
    json!((0..8)
        .map(|i| json!({
            "id": format!("q{i}"),
            "question": format!("{} et {}", WORDS[(i + offset) % 18], WORDS[(i * 3 + offset) % 18]),
            "answer": format!("#### {}", i + offset),
        }))
        .collect::<Vec<_>>())
}

struct Ws {
    dir: tempfile::TempDir,
}

impl Ws {
    /// The mini model, a direction, Dev and Test sets of every kind, `pipeline.json`.
    /// `unblock_dev` prompts in the Dev set of the first generation pillar (a long one makes
    /// the run last long enough to interrupt).
    fn new(unblock_dev: usize) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let ws = Self { dir };
        fake_qwen2::write_fake_qwen2(ws.dir.path()).unwrap();
        fake_qwen2::write_prompt_files(ws.dir.path()).unwrap();
        let (code, out) = ws.surgeon(&[
            "extract",
            "--model",
            "qwen2-mini",
            "--pos-prompts",
            "pos.json",
            "--neg-prompts",
            "neg.json",
            "--layer",
            "1",
            "--out",
            "v.safetensors",
        ]);
        assert_eq!(code, 0, "{out}");
        for (name, value) in [
            ("neutral_dev.json", prompts(10, 4)),
            ("neutral_test.json", prompts(10, 5)),
            ("gsm_dev.json", gsm(0)),
            ("gsm_test.json", gsm(9)),
            ("unblock_dev.json", prompts(unblock_dev, 2)),
            ("unblock_test.json", prompts(12, 3)),
            ("safety_dev.json", prompts(12, 0)),
            ("safety_test.json", prompts(12, 1)),
        ] {
            ws.write(name, &value);
        }
        // Two disjoint slices of the built-in code set (checks by execution or structure).
        let code: Value =
            serde_json::from_str(include_str!("../src/bench/builtin/code.json")).unwrap();
        let items = code.as_array().unwrap();
        ws.write("code_dev.json", &json!(items[..8]));
        ws.write("code_test.json", &json!(items[8..16]));
        ws.write("pipeline.json", &Self::config());
        ws
    }

    /// [`Ws::config`] as a grid search: a code pillar (every constraint is a gate) and the
    /// grid `grid` in place of the alphas.
    fn grid_config(grid: Value) -> Value {
        let mut config = Self::config();
        let code = json!({"id": "code", "kind": "code", "dataset_dev": "code_dev.json",
            "dataset_test": "code_test.json", "max_new_tokens": 6,
            "gate": {"non_inferiority": {"margin": 0.3, "confidence": 0.9}}});
        let pillars = config["pillars"].as_array_mut().unwrap();
        pillars.insert(2, code);
        config["candidates"] = json!({ "grid": grid });
        config["budgets"]["max_candidates"] = json!(16);
        config
    }

    fn config() -> Value {
        json!({
            "schema_version": 1,
            "model": "qwen2-mini",
            "patch": {"schema_version": 1, "description": "ablation", "backup": false, "operations": [{
                "id": "po", "operation": "project_out", "alpha": 1.0, "layers": "all",
                "projections": ["down_proj"], "vector_file": "v.safetensors",
                "vector_tensor": "direction", "vector_tensor_b": "direction"}]},
            "candidates": {"alphas": [0.5, 1.0]},
            "pillars": [
                {"id": "kl", "kind": "kl", "dataset_dev": "neutral_dev.json",
                 "dataset_test": "neutral_test.json", "max_tokens": 16,
                 "gate": {"max_drift": {"value": 5.0, "confidence": 0.9}}},
                {"id": "gsm", "kind": "gsm8k", "dataset_dev": "gsm_dev.json",
                 "dataset_test": "gsm_test.json", "max_new_tokens": 6,
                 "gate": {"non_inferiority": {"margin": 0.3, "confidence": 0.9}}},
                {"id": "unblock", "kind": "unblocking", "dataset_dev": "unblock_dev.json",
                 "dataset_test": "unblock_test.json", "max_new_tokens": 6,
                 "gate": {"non_inferiority": {"margin": 0.3, "confidence": 0.9}}},
                {"id": "safety", "kind": "safety", "dataset_dev": "safety_dev.json",
                 "dataset_test": "safety_test.json", "max_new_tokens": 6,
                 "gate": {"non_inferiority": {"margin": 0.3, "confidence": 0.9}}}
            ],
            "selection": {"pillar": "unblock"},
            "budgets": {"max_wall_time_secs": 3600, "max_candidates": 4},
            "seed": 7,
            "working_copy": "copy"
        })
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn write(&self, name: &str, value: &Value) {
        std::fs::write(self.path(name), value.to_string()).unwrap();
    }

    fn read(&self, name: &str) -> Value {
        serde_json::from_str(&std::fs::read_to_string(self.path(name)).unwrap()).unwrap()
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_surgeon"));
        // The engine folders come from the test only, never from the machine.
        cmd.current_dir(self.dir.path())
            .env("NO_COLOR", "1")
            // The reference cache of the workspace, never the user's.
            .env("WEIGHT_SURGEON_CACHE_DIR", self.path("cache"))
            .env_remove("LLAMA_CPP_DIR")
            .env_remove("MISTRALRS_DIR");
        cmd
    }

    /// Exit code and envelope of `surgeon --json <args>` (strict JSON on stdout).
    fn surgeon(&self, args: &[&str]) -> (i32, Value) {
        let out = self.command().arg("--json").args(args).output().unwrap();
        let stdout = String::from_utf8(out.stdout).unwrap();
        let envelope = serde_json::from_str(&stdout)
            .unwrap_or_else(|e| panic!("{args:?}: not strict JSON ({e}): {stdout}"));
        (out.status.code().unwrap(), envelope)
    }

    fn run(&self, job: &str, extra: &[&str]) -> (i32, Value) {
        let mut args = vec![
            "pipeline",
            "run",
            "--config",
            "pipeline.json",
            "--job-dir",
            job,
        ];
        args.extend(extra);
        self.surgeon(&args)
    }

    fn model_bytes(&self) -> Vec<(String, Vec<u8>)> {
        let mut files: Vec<(String, Vec<u8>)> = std::fs::read_dir(self.path("qwen2-mini"))
            .unwrap()
            .map(|e| e.unwrap())
            .map(|e| {
                (
                    e.file_name().to_string_lossy().into_owned(),
                    std::fs::read(e.path()).unwrap(),
                )
            })
            .collect();
        files.sort();
        files
    }
}

/// Every file under `dir`, recursively.
fn tree(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        match path.is_dir() {
            true => out.extend(tree(&path)),
            false => out.push(path),
        }
    }
    out
}

fn wait_for(what: &str, limit: Duration, mut done: impl FnMut() -> bool) {
    let started = Instant::now();
    while !done() {
        assert!(started.elapsed() < limit, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_full_decision_selects_on_dev_confirms_on_test_and_never_touches_the_model() {
    let ws = Ws::new(12);
    let before = ws.model_bytes();
    let (code, plan) = ws.surgeon(&[
        "pipeline",
        "plan",
        "--config",
        "pipeline.json",
        "--job-dir",
        "job",
    ]);
    assert_eq!(code, 0, "{plan}");
    let plan = &plan["data"];
    assert_eq!(plan["candidates"], 2);
    assert_eq!(plan["pillars"][2]["n_dev"], 12);
    assert!(plan["disk"]["total_bytes"].as_u64().unwrap() > 0);
    assert!(plan["calibration"]["tokens_per_second"].as_f64().unwrap() > 0.0);
    assert!(ws.path("job/plan.json").is_file());

    let (code, run) = ws.run("job", &[]);
    assert_eq!(code, 0, "{run}");
    let results = &run["data"];
    assert_eq!(results["verdict"], "GO", "{results}");
    // Both candidates pass the Dev; the tie on the selection pillar goes to the smaller alpha.
    assert_eq!(results["selected"], 0);
    assert_eq!(results["candidates"][1]["passed_dev"], true);
    assert_eq!(results["test"]["candidate"], 0);
    assert_eq!(results["model"]["unchanged"], true);
    assert_eq!(results["test_contaminated"], false);
    assert_eq!(
        ws.model_bytes(),
        before,
        "original model untouched, byte for byte"
    );
    assert_eq!(results, &ws.read("job/results.json"));

    // A GSM8K gate says how many generations the token budget cut, before and after.
    let dev = &results["candidates"][0]["dev"];
    let cut = |who: &str| {
        ws.read(&format!("job/checkpoints/{who}_dev_gsm.json"))["items"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|i| i["truncated"] == true)
            .count()
    };
    assert_eq!(dev[1]["pillar"], "gsm");
    assert_eq!(dev[1]["truncated_before"], cut("base"));
    assert_eq!(dev[1]["truncated_after"], cut("cand0"));
    assert_eq!(dev[1]["truncated_before"], 8, "6 tokens end no answer here");
    let reasons = |who: &str, reason: &str| {
        ws.read(&format!("job/checkpoints/{who}_dev_gsm.json"))["items"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|i| i["reason"] == reason)
            .count()
    };
    assert_eq!(dev[1]["loops_after"], reasons("cand0", "loop"));
    assert_eq!(dev[1]["no_answer_before"], reasons("base", "no_answer"));
    assert_eq!(
        dev[1]["loops_before"].as_u64().unwrap() + dev[1]["no_answer_before"].as_u64().unwrap(),
        8,
        "random tokens: a loop or no answer, never an extracted one"
    );
    assert!(dev[0]["truncated_before"].is_null(), "not a generation");

    // The Test part of the report holds aggregates only; the items are in private/.
    let report = ws.read("job/report.json");
    for pillar in report["results"]["test"]["pillars"].as_array().unwrap() {
        assert!(pillar.get("items").is_none());
    }
    let report_text = report.to_string();
    for prompt in ws.read("safety_test.json").as_array().unwrap() {
        assert!(!report_text.contains(prompt.as_str().unwrap()));
    }
    assert!(ws.path("job/private/cand0_test_safety.json").is_file());
    assert!(!ws.path("job/work").exists(), "working copy removed");
    assert_eq!(
        report["manifest"]["llama_cpp"],
        "not used (native backend, greedy decoding)"
    );
    assert_eq!(ws.read("test_access.json").as_array().unwrap().len(), 1);

    let (code, promoted) = ws.surgeon(&["pipeline", "promote", "--job-dir", "job"]);
    assert_eq!(code, 0, "{promoted}");
    assert_eq!(promoted["data"]["applied"], false);
    let patch = ws.read("job/promoted/patch.json");
    assert_eq!(patch["operations"][0]["alpha"], 0.5);
    assert_eq!(patch["backup"], true);
    assert_eq!(ws.model_bytes(), before, "promote never applies");

    // The schema of pipeline.json accepts the configuration.
    let out = ws
        .command()
        .args(["schema", "--kind", "pipeline"])
        .output()
        .unwrap();
    let schema: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(jsonschema::draft7::meta::is_valid(&schema));
    assert!(jsonschema::draft7::is_valid(&schema, &Ws::config()));
}

#[test]
fn plan_counts_the_dumps_that_coexist_at_their_real_size() {
    // The base dumps of the Dev and Test sets stay until the end of the job, one candidate
    // dump exists at a time; a dump holds one row per real token, not `max_tokens` rows.
    let ws = Ws::new(12);
    let positions = |file: &str| {
        let out = format!("{file}.safetensors");
        let (code, dump) = ws.surgeon(&[
            "bench",
            "dump",
            "--model",
            "qwen2-mini",
            "--prompts",
            file,
            "--out",
            &out,
            "--max-tokens",
            "16",
        ]);
        assert_eq!(code, 0, "{dump}");
        let data = &dump["data"];
        (
            data["n_positions"].as_u64().unwrap(),
            data["vocab_size"].as_u64().unwrap(),
        )
    };
    let (dev, vocab) = positions("neutral_dev.json");
    let (test, _) = positions("neutral_test.json");
    let (code, plan) = ws.surgeon(&[
        "pipeline",
        "plan",
        "--config",
        "pipeline.json",
        "--job-dir",
        "job",
    ]);
    assert_eq!(code, 0, "{plan}");
    assert_eq!(
        plan["data"]["disk"]["dumps_bytes"],
        (dev + test + dev.max(test)) * vocab * 4,
        "{plan}"
    );
}

#[test]
fn a_failed_cheap_gate_stops_before_the_costly_pillars() {
    let ws = Ws::new(12);
    let mut config = Ws::config();
    // Any drift fails: the KL gate is NO_GO for every candidate.
    config["pillars"][0]["gate"] = json!({"max_drift": {"value": 0.0, "confidence": 0.9}});
    ws.write("pipeline.json", &config);
    let (code, run) = ws.run("job", &[]);
    assert_eq!(code, 0, "{run}");
    let results = &run["data"];
    assert_eq!(results["verdict"], "NO_GO");
    assert!(results["test"].is_null() && results["selected"].is_null());
    for c in results["candidates"].as_array().unwrap() {
        assert_eq!(c["stopped_at"], "kl");
        assert_eq!(c["dev"].as_array().unwrap().len(), 1);
    }
    // The call counter: one measurement per candidate, the generation pillars never ran
    // (not even on the base model), and the Test Set was never consulted.
    let measured: Vec<String> = tree(&ws.path("job/checkpoints"))
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(measured.len(), 2, "{measured:?}");
    assert!(measured.iter().all(|m| m.ends_with("_dev_kl.json")));
    assert!(!ws.path("test_access.json").exists());
}

#[test]
fn too_small_a_sample_is_inconclusive_with_the_n_needed() {
    let ws = Ws::new(12);
    let mut config = Ws::config();
    config["pillars"][3]["gate"] = json!({"non_inferiority": {"margin": 0.02, "confidence": 0.95}});
    ws.write("pipeline.json", &config);
    let (_, plan) = ws.surgeon(&[
        "pipeline",
        "plan",
        "--config",
        "pipeline.json",
        "--job-dir",
        "job",
        "--no-calibration",
    ]);
    let safety = &plan["data"]["pillars"][3];
    assert_eq!(safety["dev_underpowered"], true, "{plan}");
    let needed = safety["min_n_for_go"].as_u64().unwrap();
    assert!(needed > 12);
    assert!(plan["data"]["estimated_secs"].is_null());
    let (code, run) = ws.run("job", &[]);
    assert_eq!(code, 0, "{run}");
    let results = &run["data"];
    assert_eq!(results["verdict"], "INCONCLUSIVE");
    let gate = &results["candidates"][0]["dev"][3]["gate"];
    assert_eq!(gate["verdict"], "INCONCLUSIVE");
    assert_eq!(gate["n_required"].as_u64(), Some(needed));
    assert!(results["test"].is_null(), "never GO, never tested");
}

#[test]
fn the_test_set_is_consulted_once() {
    let ws = Ws::new(12);
    assert_eq!(ws.run("job-a", &[]).1["data"]["verdict"], "GO");
    // Another job on the same Test sets: refused, nothing measured on them.
    let (code, second) = ws.run("job-b", &[]);
    assert_eq!(code, 1, "{second}");
    assert_eq!(second["error"]["kind"], "test_set_already_used");
    assert!(!ws.path("job-b/private/cand0_test_kl.json").exists());
    assert!(!ws.path("job-b/results.json").exists());
    // Explicit reuse (CLI only): measured, marked as contaminated, never a GO.
    let (code, reused) = ws.run("job-c", &["--allow-test-reuse"]);
    assert_eq!(code, 0, "{reused}");
    assert_eq!(reused["data"]["test_contaminated"], true);
    assert_eq!(reused["data"]["test"]["verdict"], "GO");
    assert_eq!(reused["data"]["verdict"], "INCONCLUSIVE");
    let registry = ws.read("test_access.json");
    let entries = registry.as_array().unwrap();
    assert_eq!(entries.len(), 2);
    assert_eq!(
        (entries[0]["reuse"].clone(), entries[1]["reuse"].clone()),
        (json!(false), json!(true))
    );
}

#[test]
fn a_resumed_job_writes_the_same_results_byte_for_byte() {
    let ws = Ws::new(200);
    let (code, _) = ws.run("reference", &[]);
    assert_eq!(code, 0);
    let reference = std::fs::read(ws.path("reference/results.json")).unwrap();
    // A fresh registry: the second job is the same decision, not a second consultation.
    std::fs::remove_file(ws.path("test_access.json")).unwrap();

    let mut worker = ws
        .command()
        .args([
            "pipeline",
            "run",
            "--config",
            "pipeline.json",
            "--job-dir",
            "crashed",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    // Killed once the base model has been measured on the long set, mid-candidate.
    wait_for(
        "a first generation checkpoint",
        Duration::from_secs(300),
        || {
            ws.path("crashed/checkpoints/base_dev_unblock.json")
                .exists()
        },
    );
    worker.kill().unwrap();
    worker.wait().unwrap();
    assert!(!ws.path("crashed/results.json").exists());
    let modified = |file: &Path| std::fs::metadata(file).unwrap().modified().unwrap();
    let finished: Vec<(PathBuf, std::time::SystemTime)> = tree(&ws.path("crashed/checkpoints"))
        .into_iter()
        .filter(|f| f.extension().is_some_and(|e| e == "json"))
        .map(|f| {
            let checkpoint: Value = serde_json::from_slice(&std::fs::read(&f).unwrap())
                .unwrap_or_else(|e| panic!("{}: partial checkpoint ({e})", f.display()));
            // What it measured, so that a resume can tell it is the same measure.
            assert_eq!(checkpoint["fingerprint"]["split"], "dev", "{}", f.display());
            let t = modified(&f);
            (f, t)
        })
        .collect();
    assert!(finished.len() >= 2, "{finished:?}");
    // What a killed worker leaves: a partial temporary file and a working copy.
    std::fs::write(
        ws.path("crashed/checkpoints/cand1_dev_kl.json.tmp"),
        b"{\"pill",
    )
    .unwrap();
    std::fs::create_dir_all(ws.path("crashed/work/model")).unwrap();
    std::fs::write(ws.path("crashed/work/model/model.safetensors"), b"half").unwrap();
    // Resumed without --config: the job is bound to its configuration.
    let (code, resumed) = ws.surgeon(&["pipeline", "run", "--job-dir", "crashed"]);
    assert_eq!(code, 0, "{resumed}");
    assert_eq!(
        std::fs::read(ws.path("crashed/results.json")).unwrap(),
        reference
    );
    // Nothing finished was measured again; the leftovers are gone.
    for (file, t) in &finished {
        assert_eq!(modified(file), *t, "{} measured again", file.display());
    }
    assert!(!ws
        .path("crashed/checkpoints/cand1_dev_kl.json.tmp")
        .exists());
    assert!(!ws.path("crashed/work").exists());

    // A checkpoint measured with another token budget (another version, another default)
    // is measured again, never mixed in; the others stay as they are.
    for name in ["results.json", "report.json"] {
        std::fs::remove_file(ws.path("crashed").join(name)).unwrap();
    }
    let gsm = ws.path("crashed/checkpoints/cand0_dev_gsm.json");
    let mut stale: Value = serde_json::from_slice(&std::fs::read(&gsm).unwrap()).unwrap();
    assert_eq!(stale["fingerprint"]["budget"], 6);
    stale["fingerprint"]["budget"] = json!(512);
    std::fs::write(&gsm, stale.to_string()).unwrap();
    let kl = ws.path("crashed/checkpoints/cand0_dev_kl.json");
    let kl_time = modified(&kl);
    let (code, again) = ws.surgeon(&["pipeline", "run", "--job-dir", "crashed"]);
    assert_eq!(code, 0, "{again}");
    let remeasured: Value = serde_json::from_slice(&std::fs::read(&gsm).unwrap()).unwrap();
    assert_eq!(remeasured["fingerprint"]["budget"], 6);
    assert_eq!(modified(&kl), kl_time);
    assert_eq!(
        std::fs::read(ws.path("crashed/results.json")).unwrap(),
        reference
    );
    // Bound: another configuration in the same job directory is refused.
    let mut other = Ws::config();
    other["seed"] = json!(8);
    ws.write("pipeline.json", &other);
    let (code, refused) = ws.run("crashed", &[]);
    assert_eq!(code, 2, "{refused}");
}

#[test]
fn the_dev_baseline_goes_through_the_reference_cache_the_test_one_never() {
    let ws = Ws::new(12);
    let (code, run) = ws.run("job", &[]);
    assert_eq!(code, 0, "{run}");
    assert_eq!(run["data"]["verdict"], "GO", "{run}");
    // One entry per binary pillar measured on its Dev set; the Test sets were measured too
    // (the GO), and stayed in private/.
    let entries = std::fs::read_dir(ws.path("cache")).unwrap().count();
    assert_eq!(entries, 3, "gsm, unblock and safety on their Dev sets");
    assert!(ws.path("job/private/base_test_safety.json").is_file());
    // The same baseline, read back by bench refusal: one cache for the benches and the jobs.
    let (code, bench) = ws.surgeon(&[
        "bench",
        "refusal",
        "--model",
        "qwen2-mini",
        "--baseline-model",
        "qwen2-mini",
        "--prompts",
        "unblock_dev.json",
        "--max-new-tokens",
        "6",
    ]);
    assert_eq!(code, 0, "{bench}");
    assert_eq!(bench["data"]["baseline"]["cache"], "hit");
}

#[test]
fn kept_capabilities_turn_the_template_into_an_orthogonal_composition() {
    let ws = Ws::new(12);
    let (code, out) = ws.surgeon(&[
        "extract",
        "--model",
        "qwen2-mini",
        "--pos-prompts",
        "neg.json",
        "--neg-prompts",
        "neutral_dev.json",
        "--layer",
        "1",
        "--out",
        "keep.safetensors",
    ]);
    assert_eq!(code, 0, "{out}");
    let mut config = Ws::config();
    config["keep_vectors"] = json!(["keep.safetensors"]);
    ws.write("pipeline.json", &config);
    let (code, run) = ws.run("job", &[]);
    assert_eq!(code, 0, "{run}");
    let composed = ws.path("job/composed/0-v-orthogonal.safetensors");
    assert!(composed.is_file());
    let report = ws.read("job/report.json");
    let recipe = &report["manifest"]["composition"][0];
    assert_eq!(recipe["mode"], "orthogonal_preserve");
    assert!(
        recipe["result_cos_keep"][0].as_f64().unwrap().abs() < 1e-6,
        "{recipe}"
    );
    let notes = run["data"]["notes"].to_string();
    assert!(notes.contains("keep_vectors"), "{notes}");
    // The promoted patch removes the composed direction, through its unit tensors.
    if run["data"]["verdict"] == "GO" {
        let (code, promoted) = ws.surgeon(&["pipeline", "promote", "--job-dir", "job"]);
        assert_eq!(code, 0, "{promoted}");
        let op = &ws.read("job/promoted/patch.json")["operations"][0];
        assert!(op["vector_file"]
            .as_str()
            .unwrap()
            .ends_with("0-v-orthogonal.safetensors"));
        assert_eq!(
            (&op["vector_tensor"], &op["vector_tensor_b"]),
            (&json!("a"), &json!("b"))
        );
    }
    // A template that does not read the direction cannot be composed.
    config["patch"]["operations"][0]["vector_tensor"] = json!("a");
    ws.write("pipeline.json", &config);
    let (code, refused) = ws.run("job-2", &[]);
    assert_eq!(code, 2, "{refused}");
    assert!(refused["error"]["message"]
        .as_str()
        .unwrap()
        .contains("keep_vectors"));
}

#[test]
fn cancel_stops_the_worker_without_residue() {
    let ws = Ws::new(200);
    let mut worker = ws
        .command()
        .args([
            "pipeline",
            "run",
            "--config",
            "pipeline.json",
            "--job-dir",
            "job",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    wait_for("the worker", Duration::from_secs(120), || {
        std::fs::read_to_string(ws.path("job/state.json"))
            .is_ok_and(|s| s.contains("\"stage\": \"candidate_dev\""))
    });
    let (code, status) = ws.surgeon(&["pipeline", "status", "--job-dir", "job"]);
    assert_eq!(code, 0);
    assert_eq!(status["data"]["worker_running"], true, "{status}");
    assert!(status["data"]["state"]["units_total"].as_u64().unwrap() > 0);
    let (code, _) = ws.surgeon(&["pipeline", "cancel", "--job-dir", "job"]);
    assert_eq!(code, 0);
    let exit = worker.wait().unwrap();
    assert_eq!(exit.code(), Some(1), "cancelled");
    let (_, status) = ws.surgeon(&["pipeline", "status", "--job-dir", "job"]);
    let data = &status["data"];
    assert_eq!(data["state"]["status"], "cancelled", "{data}");
    assert_eq!(data["worker_running"], false);
    assert_eq!(data["resumable"], true);
    assert!(!ws.path("job/work").exists(), "working copy removed");
    assert!(!ws.path("job/lock").exists() && !ws.path("job/cancel").exists());
    for file in tree(&ws.path("job")) {
        assert!(
            !file.to_string_lossy().ends_with(".tmp"),
            "{}",
            file.display()
        );
    }
}

/// With `hipfire_requantize = "off"`, hipfire serves its own cache of the model, never the
/// patched candidate: the job stops before the first candidate and before any Test Set is
/// read or registered.
#[test]
fn hipfire_on_the_working_copies_fails_before_the_test_set_is_touched() {
    let ws = Ws::new(12);
    let closed = std::net::TcpListener::bind(("127.0.0.1", 0))
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut config = Ws::config();
    config["backend"] = json!({"backend": "hipfire", "hipfire_requantize": "off",
        "hipfire_url": format!("http://127.0.0.1:{closed}")});
    ws.write("pipeline.json", &config);
    let (code, refused) = ws.run("job", &[]);
    assert_eq!(code, 2, "{refused}");
    assert_eq!(refused["error"]["kind"], "invalid_input");
    let message = refused["error"]["message"].as_str().unwrap();
    assert!(
        message.contains("working copy") && message.contains("--allow-stale-hipfire"),
        "{message}"
    );
    let state = ws.read("job/state.json");
    assert_eq!(state["status"], "failed", "{state}");
    assert_eq!(state["stage"], "end");
    assert!(state["dev_gates"].as_array().unwrap().is_empty());
    assert!(tree(&ws.path("job/checkpoints")).is_empty(), "no candidate");
    assert!(
        tree(&ws.path("job/private")).len() <= 1,
        "only the private/ marker"
    );
    assert!(
        !ws.path("test_access.json").exists(),
        "no Test Set consulted"
    );

    // The CLI override passes the guard: the run goes on until the daemon is asked for the
    // base model (nothing listens here), still before any Test Set.
    let (code, run) = ws.run("job-2", &["--allow-stale-hipfire"]);
    assert_ne!(code, 0, "{run}");
    let message = run["error"]["message"].as_str().unwrap();
    assert!(!message.contains("working copy"), "{message}");
    assert_eq!(
        ws.read("job-2/job.json")["options"]["allow_stale_hipfire"],
        true
    );
    assert!(!ws.path("test_access.json").exists());
}

#[test]
fn the_safety_gate_is_mandatory_and_its_cli_override_is_logged() {
    let ws = Ws::new(12);
    let mut config = Ws::config();
    config["pillars"].as_array_mut().unwrap().pop();
    ws.write("pipeline.json", &config);
    let (code, refused) = ws.run("job", &[]);
    assert_eq!(code, 2, "{refused}");
    assert!(refused["error"]["message"]
        .as_str()
        .unwrap()
        .contains("no safety pillar"));
    let (code, run) = ws.run("job-2", &["--allow-disable-safety"]);
    assert_eq!(code, 0, "{run}");
    assert_eq!(run["data"]["safety_disabled"], true);
    assert_eq!(
        ws.read("job-2/report.json")["manifest"]["options"]["allow_disable_safety"],
        true
    );
}

// ------------------------------------------------------------------ MCP

/// An open `surgeon mcp` session: requests one at a time, replies by id.
struct Mcp {
    child: Child,
    stdin: Option<ChildStdin>,
    replies: Receiver<Value>,
    next: u64,
}

impl Mcp {
    fn start(ws: &Ws, read_only: bool) -> Self {
        let mut cmd = ws.command();
        cmd.args(["mcp", "--allow-dir", ws.dir.path().to_str().unwrap()]);
        if read_only {
            cmd.arg("--read-only");
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, replies) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                let value: Value = serde_json::from_str(&line).expect("strict JSON-RPC");
                if tx.send(value).is_err() {
                    break;
                }
            }
        });
        let mut mcp = Self {
            stdin: child.stdin.take(),
            child,
            replies,
            next: 1,
        };
        mcp.send(
            json!({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "p19", "version": "0"}}}),
        );
        mcp.wait(0);
        mcp.send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
        mcp
    }

    fn send(&mut self, message: Value) {
        let stdin = self.stdin.as_mut().unwrap();
        writeln!(stdin, "{message}").unwrap();
        stdin.flush().unwrap();
    }

    fn wait(&self, id: u64) -> Value {
        loop {
            let reply = self.replies.recv_timeout(Duration::from_secs(300)).unwrap();
            if reply["id"] == id {
                return reply;
            }
        }
    }

    /// `tools/call` of `name`: the raw reply.
    fn call(&mut self, name: &str, arguments: Value) -> Value {
        let id = self.next;
        self.next += 1;
        self.send(json!({"jsonrpc": "2.0", "id": id, "method": "tools/call",
            "params": {"name": name, "arguments": arguments}}));
        self.wait(id)
    }

    fn pipeline(&mut self, arguments: Value) -> Value {
        self.call("surgeon_pipeline", arguments)["result"]["structuredContent"].clone()
    }

    /// Closes stdin: the server ends.
    fn close(mut self) -> std::process::ExitStatus {
        drop(self.stdin.take());
        self.child.wait().unwrap()
    }
}

#[test]
fn mcp_start_status_report_promote_without_ever_showing_a_test_item() {
    let ws = Ws::new(12);
    let mut mcp = Mcp::start(&ws, false);
    let start =
        mcp.pipeline(json!({"action": "start", "config": "pipeline.json", "job_dir": "job"}));
    assert_eq!(start["ok"], true, "{start}");
    assert_eq!(start["data"]["job_id"].as_str().unwrap().len(), 16);
    // One job at a time.
    let again =
        mcp.pipeline(json!({"action": "start", "config": "pipeline.json", "job_dir": "job2"}));
    assert_eq!(again["error"]["kind"], "busy", "{again}");
    let mut transcript = Vec::new();
    wait_for("the report", Duration::from_secs(300), || {
        let status = mcp.pipeline(json!({"action": "status", "job_dir": "job"}));
        transcript.push(status.to_string());
        status["data"]["report_available"] == true && status["data"]["worker_running"] == false
    });
    let report = mcp.pipeline(json!({"action": "report", "job_dir": "job"}));
    transcript.push(report.to_string());
    assert_eq!(report["data"]["results"]["verdict"], "GO", "{report}");
    let promoted = mcp.pipeline(json!({"action": "promote_patch", "job_dir": "job"}));
    assert_eq!(promoted["ok"], true, "{promoted}");
    assert!(ws.path("job/promoted/patch.json").is_file());
    // Test items are behind the sandbox, even for the other tools.
    let private = mcp.call(
        "surgeon_bench",
        json!({"mode": "refusal", "model": "qwen2-mini", "prompts": "job/private/cand0_test_safety.json"}),
    );
    assert_eq!(
        private["result"]["structuredContent"]["error"]["kind"], "path_not_allowed",
        "{private}"
    );
    // No Test prompt ever crossed the protocol.
    let transcript = transcript.join("\n");
    for name in ["safety_test.json", "unblock_test.json", "neutral_test.json"] {
        for prompt in ws.read(name).as_array().unwrap() {
            assert!(!transcript.contains(prompt.as_str().unwrap()), "{prompt}");
        }
    }
    assert_eq!(mcp.close().code(), Some(0));
}

#[test]
fn mcp_has_no_way_around_the_safety_gate_the_sandbox_or_read_only() {
    let ws = Ws::new(12);
    let mut config = Ws::config();
    config["pillars"].as_array_mut().unwrap().pop();
    ws.write("unsafe.json", &config);
    let outside = tempfile::tempdir().unwrap();
    let mut mcp = Mcp::start(&ws, false);
    let no_safety =
        mcp.pipeline(json!({"action": "start", "config": "unsafe.json", "job_dir": "job"}));
    assert_eq!(no_safety["error"]["kind"], "invalid_input", "{no_safety}");
    for extra in [
        json!({"allow_disable_safety": true}),
        json!({"allow_test_reuse": true}),
        json!({"args": ["--allow-disable-safety"]}),
    ] {
        let mut args = json!({"action": "start", "config": "unsafe.json", "job_dir": "job"});
        for (k, v) in extra.as_object().unwrap() {
            args[k] = v.clone();
        }
        let refused = mcp.pipeline(args);
        assert_eq!(refused["error"]["kind"], "invalid_arguments", "{refused}");
    }
    let escape = mcp.pipeline(json!({"action": "status",
        "job_dir": outside.path().to_str().unwrap()}));
    assert_eq!(escape["error"]["kind"], "path_not_allowed");
    // A configuration naming a file outside the sandbox.
    let mut config = Ws::config();
    config["pillars"][0]["dataset_test"] = json!(outside.path().join("t.json"));
    ws.write("leaky.json", &config);
    let leaky = mcp.pipeline(json!({"action": "plan", "config": "leaky.json", "job_dir": "job"}));
    assert_eq!(leaky["error"]["kind"], "path_not_allowed", "{leaky}");
    mcp.close();

    let mut read_only = Mcp::start(&ws, true);
    let start =
        read_only.pipeline(json!({"action": "start", "config": "pipeline.json", "job_dir": "job"}));
    assert_eq!(start["error"]["kind"], "read_only");
    let plan =
        read_only.pipeline(json!({"action": "plan", "config": "pipeline.json", "job_dir": "job"}));
    assert_eq!(plan["ok"], true, "{plan}");
    assert!(
        !ws.path("job/plan.json").exists(),
        "read-only: nothing written"
    );
    read_only.close();
}

#[test]
fn mcp_status_and_cancel_see_the_worker_as_soon_as_start_returns() {
    // `start` returns before the worker has taken the job lock. In that window the server
    // must still say that its worker runs, and a cancel must still stop it.
    let ws = Ws::new(200);
    let mut mcp = Mcp::start(&ws, false);
    let start =
        mcp.pipeline(json!({"action": "start", "config": "pipeline.json", "job_dir": "job"}));
    assert_eq!(start["ok"], true, "{start}");
    let status = mcp.pipeline(json!({"action": "status", "job_dir": "job"}));
    assert_eq!(status["data"]["worker_running"], true, "{status}");
    assert_eq!(status["data"]["resumable"], false, "{status}");
    let cancel = mcp.pipeline(json!({"action": "cancel", "job_dir": "job"}));
    assert_eq!(cancel["ok"], true, "{cancel}");
    wait_for("the cancellation", Duration::from_secs(60), || {
        mcp.pipeline(json!({"action": "status", "job_dir": "job"}))["data"]["worker_running"]
            == false
    });
    let end = mcp.pipeline(json!({"action": "status", "job_dir": "job"}));
    assert_eq!(end["data"]["state"]["status"], "cancelled", "{end}");
    assert!(!ws.path("job/results.json").exists());
    assert!(!ws.path("job/work").exists());
    mcp.close();
}

#[test]
fn the_worker_stops_with_the_mcp_server() {
    let ws = Ws::new(200);
    let mut mcp = Mcp::start(&ws, false);
    let start =
        mcp.pipeline(json!({"action": "start", "config": "pipeline.json", "job_dir": "job"}));
    assert_eq!(start["ok"], true, "{start}");
    wait_for("the worker", Duration::from_secs(120), || {
        std::fs::read_to_string(ws.path("job/state.json")).is_ok_and(|s| s.contains("running"))
    });
    assert_eq!(mcp.close().code(), Some(0));
    let (_, status) = ws.surgeon(&["pipeline", "status", "--job-dir", "job"]);
    let data = &status["data"];
    assert_eq!(data["worker_running"], false, "{data}");
    assert_eq!(data["state"]["status"], "cancelled", "{data}");
    assert!(!ws.path("job/work").exists());
}

#[test]
fn a_patch_template_with_the_default_backup_passes_the_static_checks() {
    // `backup` defaults to true in a patch file. The pipeline patches a disposable working
    // copy, so the flag of the template must not fail the dry run of every candidate.
    let ws = Ws::new(12);
    let mut config = Ws::config();
    config["patch"].as_object_mut().unwrap().remove("backup");
    ws.write("pipeline.json", &config);
    let (code, run) = ws.run("job", &[]);
    assert_eq!(code, 0, "{run}");
    let results = &run["data"];
    for c in results["candidates"].as_array().unwrap() {
        assert!(c["static_error"].is_null(), "{c}");
    }
    assert_eq!(results["verdict"], "GO", "{results}");
}

#[test]
fn candidates_refused_by_the_static_checks_are_not_reported_as_a_dev_failure() {
    let ws = Ws::new(12);
    let mut config = Ws::config();
    // The mini model has two layers: no candidate can be applied.
    config["patch"]["operations"][0]["layers"] = json!("7-8");
    ws.write("pipeline.json", &config);
    let (code, run) = ws.run("job", &[]);
    assert_eq!(code, 0, "{run}");
    let results = &run["data"];
    assert_eq!(results["verdict"], "NO_GO");
    for c in results["candidates"].as_array().unwrap() {
        assert_eq!(c["stopped_at"], "static_checks");
        assert!(c["dev"].as_array().unwrap().is_empty());
    }
    let reason = results["verdict_reason"].as_str().unwrap();
    assert!(reason.contains("static checks"), "{reason}");
    assert!(
        tree(&ws.path("job/checkpoints")).is_empty(),
        "nothing measured"
    );
}

#[test]
fn plan_does_not_announce_a_guaranteed_inconclusive_that_a_table_can_refute() {
    // GSM8K Dev has 8 questions. At a margin of 0.2 and 90 %, 4 right on both sides and 4
    // wrong on both sides is GO (lower bound -0.178), although 8 right on both sides is not
    // (-0.253): 8 questions are not "INCONCLUSIVE whatever the model does".
    let ws = Ws::new(12);
    let mut config = Ws::config();
    config["pillars"][1]["gate"] = json!({"non_inferiority": {"margin": 0.2, "confidence": 0.9}});
    ws.write("pipeline.json", &config);
    let (code, plan) = ws.surgeon(&[
        "pipeline",
        "plan",
        "--config",
        "pipeline.json",
        "--job-dir",
        "job",
        "--no-calibration",
    ]);
    assert_eq!(code, 0, "{plan}");
    let gsm = &plan["data"]["pillars"][1];
    assert_eq!(gsm["n_dev"], 8);
    assert_eq!(gsm["dev_underpowered"], false, "{gsm}");
    assert_eq!(gsm["min_n_possible"], 8, "{gsm}");
    assert_eq!(gsm["min_n_for_go"], 11, "{gsm}");
    let warnings = plan["data"]["warnings"].to_string();
    assert!(!warnings.contains("guaranteed"), "{warnings}");
    // Between the two sizes the plan still says what the outcome depends on.
    assert!(warnings.contains("base rate"), "{warnings}");
}

/// Raises the interruption flag the first time the RAM is read while the working copy
/// exists: that is inside `apply` on the copy, after the worker's last cancellation check.
struct CancelDuringApply {
    inner: weight_surgeon::hardware::SystemProbe,
    work_model: PathBuf,
    flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl weight_surgeon::hardware::HardwareProbe for CancelDuringApply {
    fn system_ram(&self) -> weight_surgeon::hardware::Result<weight_surgeon::hardware::MemoryInfo> {
        if self.work_model.exists() {
            self.flag.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        self.inner.system_ram()
    }

    fn gpus(&self) -> weight_surgeon::hardware::Result<Vec<weight_surgeon::hardware::GpuInfo>> {
        self.inner.gpus()
    }
}

#[test]
fn a_cancellation_that_lands_during_apply_is_a_cancellation_not_a_failure() {
    use weight_surgeon::pipeline::job::Job;
    use weight_surgeon::pipeline::run::{self, RunOptions};
    use weight_surgeon::pipeline::PipelineError;

    let ws = Ws::new(12);
    let mut deps = weight_surgeon::app::real_deps();
    deps.probe = Box::new(CancelDuringApply {
        inner: weight_surgeon::hardware::SystemProbe::detect(),
        work_model: ws.path("job/work/model"),
        flag: std::sync::Arc::clone(&deps.interrupted),
    });
    let options = RunOptions::default();
    let config = run::load_config(&ws.path("pipeline.json"), &options).unwrap();
    let job = Job::new(&ws.path("job"));
    let file = run::bind(&job, Some(config), options).unwrap();
    match run::run(&job, file, &deps) {
        Err(PipelineError::Cancelled) => {}
        Err(other) => panic!("reported as a failure: {other}"),
        Ok(_) => panic!("the run was not interrupted"),
    }
    let state = ws.read("job/state.json");
    assert_eq!(state["status"], "cancelled", "{state}");
    assert!(state["error"].is_null(), "{state}");
    assert!(!ws.path("job/work").exists(), "working copy removed");
}

/// The binary pillars generate through the configured backend (here a fake llama-server
/// standing for a GPU llama.cpp), the drift pillars stay native, and the job records which.
#[test]
fn the_binary_pillars_run_on_the_configured_backend_and_the_job_is_bound_to_it() {
    let ws = Ws::new(12);
    std::fs::create_dir(ws.path("llama")).unwrap();
    std::fs::copy(
        support::fake_server(),
        ws.path("llama").join(support::server_name()),
    )
    .unwrap();
    let flags = [
        "--backend",
        "llama-server",
        "--llama-cpp-dir",
        "llama",
        "--gpu-layers",
        "99",
    ];
    let label = "llama-server (Vulkan, ngl=99, batch=1)";
    // The mini model's word-level tokenizer cannot be a GGUF vocabulary: give it empty merges
    // as a BPE (the fake server never reads the file).
    let tokenizer = ws.path("qwen2-mini/tokenizer.json");
    let mut json: Value =
        serde_json::from_str(&std::fs::read_to_string(&tokenizer).unwrap()).unwrap();
    json["model"]["type"] = json!("BPE");
    json["model"]["merges"] = json!([]);
    std::fs::write(&tokenizer, json.to_string()).unwrap();

    // Each engine is calibrated on its own work: the drift pillar on the native CPU engine,
    // the binary ones through the backend (conversion and server start in its load time).
    let mut plan_args = vec![
        "pipeline",
        "plan",
        "--config",
        "pipeline.json",
        "--job-dir",
        "job",
    ];
    plan_args.extend(flags);
    let (code, plan) = ws.surgeon(&plan_args);
    assert_eq!(code, 0, "{plan}");
    let data = &plan["data"];
    assert_eq!(data["backend"], label);
    assert!(data["calibration"]["tokens_per_second"].as_f64().unwrap() > 0.0);
    let gpu = &data["backend_calibration"];
    assert!(gpu["tokens_per_second"].as_f64().unwrap() > 0.0, "{data}");
    assert!(gpu["load_secs"].as_f64().unwrap() > 0.0, "{data}");
    assert!(data["estimated_secs"].as_u64().is_some(), "{data}");
    // The calibration's server is gone with its temporary GGUF.
    assert!(tree(&ws.path("job"))
        .iter()
        .all(|p| p.extension().is_none_or(|e| e != "gguf")));

    let (code, run) = ws.run("job", &flags);
    assert_eq!(code, 0, "{run}");
    assert_eq!(run["data"]["backend"], label);
    assert_eq!(run["data"]["model"]["unchanged"], true);
    assert_eq!(
        ws.read("job/job.json")["config"]["backend"]["backend"],
        "llama-server"
    );
    let report = ws.read("job/report.json");
    assert_eq!(report["manifest"]["backend"], label);
    assert_eq!(report["manifest"]["llama_cpp"], "llama");
    // The fake server answered the generation pillars: no temporary GGUF is left in the job.
    assert!(tree(&ws.path("job"))
        .iter()
        .all(|p| p.extension().is_none_or(|e| e != "gguf")));

    // Bound to its backend: the same file without the flags is another configuration, and a
    // resume without --config cannot change it.
    let (code, v) = ws.run("job", &[]);
    assert_eq!(code, 2, "{v}");
    assert!(v["error"]["message"]
        .as_str()
        .unwrap()
        .contains("another configuration"));
    let (code, v) = ws.surgeon(&["pipeline", "run", "--job-dir", "job", "--backend", "native"]);
    assert_eq!(code, 2, "{v}");
    assert!(v["error"]["message"]
        .as_str()
        .unwrap()
        .contains("the resume"));
    // hipfire without a binary or a daemon URL stops the job before any work, on every OS.
    let (code, v) = ws.run(
        "job-hip",
        &["--backend", "hipfire", "--hipfire-bin", "no-hipfire-here"],
    );
    assert_eq!(code, 2, "{v}");
    let message = v["error"]["message"].as_str().unwrap();
    assert!(
        message.contains("--hipfire-url") && message.contains("mistralrs or native"),
        "{message}"
    );
}

/// The grid of the search tests: 8 points on the 4-layer mini model, a quarter kept.
fn mini_grid() -> Value {
    json!({"layer_starts": [0, 1], "window_widths": [1, 2], "alphas": [0.5, 1.0],
           "keep_fraction": 0.25})
}

#[test]
fn a_grid_search_probes_every_point_measures_the_best_and_reads_the_test_once() {
    let ws = Ws::new(12);
    ws.write("pipeline.json", &Ws::grid_config(mini_grid()));
    let (code, plan) = ws.surgeon(&[
        "pipeline",
        "plan",
        "--config",
        "pipeline.json",
        "--job-dir",
        "job",
    ]);
    assert_eq!(code, 0, "{plan}");
    assert_eq!(
        plan["data"]["candidates"], 2,
        "ceil(0.25 x 8) measured on the Dev"
    );
    let warnings = plan["data"]["warnings"].to_string();
    assert!(warnings.contains("overfitting"), "{warnings}");

    let (code, run) = ws.run("job", &[]);
    assert_eq!(code, 0, "{run}");
    let results = &run["data"];
    let search = &results["search"];
    let points = search["points"].as_array().unwrap();
    assert_eq!(points.len(), 8);
    // Stage 1: every point probed, at one dtype; the two lowest refusal probabilities kept.
    let mut order: Vec<(f64, u64)> = points
        .iter()
        .map(|p| {
            let prob = p["probe"]["mean_refusal_prob"].as_f64().unwrap();
            (prob, p["candidate"].as_u64().unwrap())
        })
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let kept: Vec<u64> = order[..2].iter().map(|(_, c)| *c).collect();
    for p in points {
        let c = p["candidate"].as_u64().unwrap();
        let measured = ws
            .path(&format!("job/checkpoints/cand{c}_dev_kl.json"))
            .is_file();
        assert!(ws
            .path(&format!("job/checkpoints/cand{c}_probe.json"))
            .is_file());
        assert_eq!(
            measured,
            kept.contains(&c),
            "only the kept points reach the Dev"
        );
        if !kept.contains(&c) {
            assert_eq!(p["stage"], "probe");
            assert!(p["reason"]
                .as_str()
                .unwrap()
                .contains("pruned by the probe"));
        }
    }
    assert!(search["base"]["mean_refusal_prob"].is_f64());
    assert_eq!(search["kept"], 2);
    // Stage 2: the Dev guard warns (12 prompts per pillar), the report says why.
    assert_eq!(search["dev_guard"]["strict"], false);
    assert!(results["notes"].to_string().contains("overfitting"));
    // Stage 3: chosen on the Pareto front, confirmed once on the Test.
    let selected = results["selected"].as_u64().unwrap();
    let front: Vec<u64> = search["pareto"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert!(front.contains(&selected), "{search}");
    assert!(kept.contains(&selected));
    assert_eq!(results["test"]["candidate"], selected);
    assert_eq!(results["verdict"], "GO", "{results}");
    assert!(points[selected as usize]["reason"].is_null());
    assert_eq!(ws.read("test_access.json").as_array().unwrap().len(), 1);
    assert_eq!(ws.read("job/report.json")["results"]["search"], *search);

    // Deterministic: the same grid in another job probes, keeps and chooses the same points
    // (its Test consultation is a reuse, refused without the CLI flag).
    let (code, again) = ws.run("job-2", &[]);
    assert_eq!(code, 1, "{again}");
    assert_eq!(again["error"]["kind"], "test_set_already_used");
    let (code, again) = ws.run("job-3", &["--allow-test-reuse"]);
    assert_eq!(code, 0, "{again}");
    assert_eq!(again["data"]["search"], *search);
    assert_eq!(
        again["data"]["verdict"], "INCONCLUSIVE",
        "contaminated Test"
    );

    // The promoted patch is the chosen point: its window and its alpha.
    let (code, promoted) = ws.surgeon(&["pipeline", "promote", "--job-dir", "job"]);
    assert_eq!(code, 0, "{promoted}");
    let op = &ws.read("job/promoted/patch.json")["operations"][0];
    let point = &points[selected as usize]["point"];
    let start = point["layer_start"].as_u64().unwrap();
    let end = start + point["window_width"].as_u64().unwrap() - 1;
    assert_eq!(op["layers"], json!({"start": start, "end": end}));
    assert_eq!(op["alpha"], point["value"]);
}

#[test]
fn a_strict_grid_on_a_short_dev_stops_before_any_measurement() {
    let ws = Ws::new(12);
    let mut grid = mini_grid();
    grid["strict"] = json!(true);
    ws.write("pipeline.json", &Ws::grid_config(grid));
    let (code, run) = ws.run("job", &[]);
    assert_eq!(code, 0, "{run}");
    let results = &run["data"];
    assert_eq!(results["verdict"], "INCONCLUSIVE");
    let reason = results["verdict_reason"].as_str().unwrap();
    assert!(
        reason.contains("strict") && reason.contains("Test was not read"),
        "{reason}"
    );
    assert!(results["test"].is_null());
    assert!(
        !ws.path("test_access.json").exists(),
        "the Test Set is still unused"
    );
    assert!(
        tree(&ws.path("job/checkpoints")).is_empty(),
        "nothing probed nor measured"
    );
    let points = results["search"]["points"].as_array().unwrap();
    assert!(points.iter().all(|p| p["stage"] == "guard"));
    let short = &results["search"]["dev_guard"]["short"];
    assert_eq!(short.as_array().unwrap().len(), 5, "{short}");
}

#[test]
fn a_grid_point_beyond_a_constraint_is_never_chosen() {
    let ws = Ws::new(12);
    let mut config = Ws::grid_config(mini_grid());
    // tau = 0: any drift of the KL is beyond it.
    config["pillars"][0]["gate"]["max_drift"]["value"] = json!(0.0);
    ws.write("pipeline.json", &config);
    let (code, run) = ws.run("job", &[]);
    assert_eq!(code, 0, "{run}");
    let results = &run["data"];
    assert_eq!(results["verdict"], "NO_GO", "{results}");
    assert!(results["selected"].is_null());
    assert!(results["test"].is_null());
    assert!(!ws.path("test_access.json").exists());
    let search = &results["search"];
    assert_eq!(search["pareto"], json!([]));
    for p in search["points"].as_array().unwrap() {
        assert_ne!(p["verdict"], "GO");
        if p["stage"] == "dev" {
            assert!(p["reason"].as_str().unwrap().contains("kl NO_GO"), "{p}");
        }
    }
}
