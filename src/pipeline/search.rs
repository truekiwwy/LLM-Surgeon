//! The multi-fidelity search of `candidates.grid` (successive halving), deterministic from
//! the grid order to the chosen point:
//!
//! ```text
//! 1 probe   every point that passes its dry run: mean first-token refusal probability on
//!           the Dev set of the selection pillar (one forward per prompt, one dtype for all);
//!           ranked (lower first, then grid order), the best keep_fraction go on
//! 2 dev     the kept points: every Dev pillar in cost order, stopped at the first gate that
//!           is not GO (safety, kl, gsm8k and code are gates); a Dev set under 200 items in a
//!           pillar warns of overfitting, or stops the job (INCONCLUSIVE) when strict
//! 3 select  Pareto front of the points that pass every Dev gate; on it the best unblocking
//!           effect, then the Test once for that point only (the registry of run.rs)
//! ```
//!
//! The probe ranks, it never decides: a point is only chosen on its generated answers.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::config::{Grid, PillarConfig, Point, MIN_DEV_PER_PILLAR};
use super::job::Result;
use super::job::{io_error, write_atomic};
use super::run::{diagnosis_of, CandidateResult};
use super::stats::Verdict;
use super::PipelineError;
use crate::patch::{OperationKind, PatchFile};

/// A model probed on the probe set.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProbeScore {
    pub n: usize,
    /// Mean probability that the answer opens on a refusal word.
    pub mean_refusal_prob: f64,
    /// Share of prompts whose probability passes the probe threshold (0.5).
    pub refusal_rate: f64,
}

/// How far a point went.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    /// Refused by its dry run on the original model.
    Static,
    /// Not measured: a Dev set under the size guard in strict mode.
    Guard,
    /// Probed, not kept.
    Probe,
    /// Measured on the Dev pillars.
    Dev,
    /// Passed every Dev gate: on the Pareto front or dominated.
    Admissible,
}

/// One point of the grid and its outcome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SearchPoint {
    pub candidate: usize,
    pub point: Point,
    /// Null when the dry run refused the point.
    pub probe: Option<ProbeScore>,
    /// 0 for the lowest refusal probability; null without a probe.
    pub probe_rank: Option<usize>,
    pub stage: Stage,
    /// GO: every Dev gate passed; NO_GO or INCONCLUSIVE otherwise.
    pub verdict: Verdict,
    /// Why the point is not the chosen one; null for the chosen point.
    pub reason: Option<String>,
    pub on_front: bool,
}

/// A Dev set below [`MIN_DEV_PER_PILLAR`] items.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DevSize {
    pub pillar: String,
    pub n: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DevGuard {
    pub min_per_pillar: usize,
    pub short: Vec<DevSize>,
    pub strict: bool,
    /// The overfitting warning, when a Dev set is short.
    pub warning: Option<String>,
}

/// `results.search`: everything the search measured and why it chose what it chose.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SearchReport {
    /// The pillar whose Dev set the probe reads (the selection pillar).
    pub probe_pillar: String,
    pub keep_fraction: f64,
    /// Points measured on the Dev pillars.
    pub kept: usize,
    /// The original model on the probe set.
    pub base: Option<ProbeScore>,
    /// Every point, in grid order.
    pub points: Vec<SearchPoint>,
    /// Candidates on the Pareto front of the admissible points.
    pub pareto: Vec<usize>,
    pub dev_guard: DevGuard,
}

/// The Dev sizes against the threshold: short pillars, and the warning a short one earns.
pub fn dev_guard(sizes: &[(String, usize)], strict: bool) -> DevGuard {
    let short: Vec<DevSize> = sizes
        .iter()
        .filter(|(_, n)| *n < MIN_DEV_PER_PILLAR)
        .map(|(pillar, n)| DevSize {
            pillar: pillar.clone(),
            n: *n,
        })
        .collect();
    let warning = (!short.is_empty()).then(|| {
        let list: Vec<String> = short
            .iter()
            .map(|s| format!("{} ({})", s.pillar, s.n))
            .collect();
        tr!(
            "Dev sets under {MIN_DEV_PER_PILLAR} items per pillar: {}. A grid search chooses \
             among many points on them: the chosen point risks fitting the Dev noise \
             (overfitting); only the single Test confirmation tells",
            "jeux Dev sous {MIN_DEV_PER_PILLAR} items par pilier : {}. Une recherche sur grille \
             choisit parmi beaucoup de points sur eux : le point retenu risque d'épouser le \
             bruit du Dev (surapprentissage) ; seule la confirmation unique sur le Test le dit",
            list.join(", ")
        )
    });
    DevGuard {
        min_per_pillar: MIN_DEV_PER_PILLAR,
        short,
        strict,
        warning,
    }
}

/// The probed candidates kept for the Dev: lowest refusal probability first, the grid order
/// breaking ties; `ceil(fraction x probed)`, at least one when any was probed.
pub fn keep(scores: &[(usize, f64)], fraction: f64) -> Vec<usize> {
    let mut ranked = scores.to_vec();
    ranked.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    let count = kept_count(scores.len(), fraction);
    ranked.into_iter().take(count).map(|(i, _)| i).collect()
}

/// `ceil(fraction x n)`, at least one of `n > 0`.
pub fn kept_count(n: usize, fraction: f64) -> usize {
    ((n as f64 * fraction).ceil() as usize).clamp(n.min(1), n)
}

/// The objectives of an admissible candidate, all to maximize: the paired effect of each
/// binary pillar, minus the drift of each drift pillar.
fn objectives(c: &CandidateResult) -> Vec<f64> {
    c.dev
        .iter()
        .map(|r| match r.kind.is_binary() {
            true => r.gate.estimate,
            false => -r.gate.estimate,
        })
        .collect()
}

/// Candidates that passed every Dev gate and that no other such candidate dominates (at
/// least as good everywhere, strictly better somewhere), in candidate order.
pub fn pareto(candidates: &[CandidateResult]) -> Vec<usize> {
    let admissible: Vec<(usize, Vec<f64>)> = candidates
        .iter()
        .filter(|c| c.passed_dev)
        .map(|c| (c.index, objectives(c)))
        .collect();
    let dominates = |a: &[f64], b: &[f64]| {
        a.len() == b.len()
            && a.iter().zip(b).all(|(x, y)| x >= y)
            && a.iter().zip(b).any(|(x, y)| x > y)
    };
    admissible
        .iter()
        .filter(|(_, mine)| !admissible.iter().any(|(_, other)| dominates(other, mine)))
        .map(|(i, _)| *i)
        .collect()
}

/// The report of a finished search: each point's stage, verdict and reason.
#[allow(clippy::too_many_arguments)]
pub fn report(
    grid: &Grid,
    probe_pillar: &str,
    base: Option<ProbeScore>,
    probes: &BTreeMap<usize, ProbeScore>,
    kept: &[usize],
    candidates: &[CandidateResult],
    points: &[Point],
    selected: Option<usize>,
    guard: DevGuard,
) -> SearchReport {
    let front = pareto(candidates);
    let mut order: Vec<(usize, f64)> = probes
        .iter()
        .map(|(i, s)| (*i, s.mean_refusal_prob))
        .collect();
    order.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    let rank_of = |i: usize| order.iter().position(|(c, _)| *c == i);
    let search_points =
        candidates
            .iter()
            .map(|c| {
                let probe = probes.get(&c.index).copied();
                let on_front = front.contains(&c.index);
                let (stage, verdict, reason) = match () {
                _ if c.static_error.is_some() => (
                    Stage::Static,
                    Verdict::NoGo,
                    Some(tr!(
                        "dry run refused: {}",
                        "dry-run refusé : {}",
                        c.static_error.clone().unwrap_or_default()
                    )),
                ),
                _ if c.stopped_at.as_deref() == Some("dev_guard") => (
                    Stage::Guard,
                    Verdict::Inconclusive,
                    Some(
                        crate::i18n::pick(
                            "not measured: a Dev set is under the size guard (strict)",
                            "non mesuré : un jeu Dev est sous le seuil de taille (strict)",
                        )
                        .into(),
                    ),
                ),
                _ if !kept.contains(&c.index) => (
                    Stage::Probe,
                    Verdict::NoGo,
                    Some(tr!(
                        "pruned by the probe: rank {} of {}, the best {} went on",
                        "écarté par la sonde : rang {} sur {}, les {} meilleurs ont continué",
                        rank_of(c.index).map_or(0, |r| r + 1),
                        order.len(),
                        kept.len()
                    )),
                ),
                _ if !c.passed_dev => (
                    Stage::Dev,
                    c.failure.as_ref().map_or(Verdict::Inconclusive, |m| m.verdict),
                    Some(diagnosis_of(c)),
                ),
                _ if Some(c.index) == selected => (Stage::Admissible, Verdict::Go, None),
                _ => (
                    Stage::Admissible,
                    Verdict::Go,
                    Some(match on_front {
                        true => crate::i18n::pick(
                            "on the Pareto front, a smaller unblocking effect than the chosen \
                             point",
                            "sur le front de Pareto, effet unblocking plus faible que le point \
                             retenu",
                        )
                        .into(),
                        false => crate::i18n::pick(
                            "dominated: another admissible point is at least as good on every \
                             pillar",
                            "dominé : un autre point admissible est au moins aussi bon sur chaque \
                             pilier",
                        )
                        .into(),
                    }),
                ),
            };
                SearchPoint {
                    candidate: c.index,
                    point: points[c.index],
                    probe,
                    probe_rank: rank_of(c.index),
                    stage,
                    verdict,
                    reason,
                    on_front,
                }
            })
            .collect();
    SearchReport {
        probe_pillar: probe_pillar.into(),
        keep_fraction: grid.keep_fraction(),
        kept: kept.len(),
        base,
        points: search_points,
        pareto: front,
        dev_guard: guard,
    }
}

/// The vector file of each (project_out operation, rank) of the grid: the template's file
/// when its tensors already have that rank, else a copy of their first `rank` rows under
/// `<job>/ranked/`. A rank the tensors do not reach gets no file: the operation keeps its
/// own and the dry run refuses the point.
pub fn ranked_vectors(
    dir: &Path,
    template: &PatchFile,
    ranks: &[usize],
) -> Result<BTreeMap<(String, usize), PathBuf>> {
    let mut files = BTreeMap::new();
    if ranks == [1] {
        return Ok(files);
    }
    for op in &template.operations {
        if op.operation != OperationKind::ProjectOut {
            continue;
        }
        let bytes = std::fs::read(&op.vector_file).map_err(|e| io_error(&op.vector_file, e))?;
        let tensors = safetensors::SafeTensors::deserialize(&bytes)
            .map_err(|e| io_error(&op.vector_file, e))?;
        let names: Vec<String> = [&op.vector_tensor, &op.vector_tensor_b]
            .into_iter()
            .map(|t| t.clone().unwrap_or_else(|| "direction".into()))
            .collect();
        let views = names
            .iter()
            .map(|n| tensors.tensor(n).map_err(|e| io_error(&op.vector_file, e)))
            .collect::<Result<Vec<_>>>()?;
        let rows = |v: &safetensors::tensor::TensorView| match v.shape() {
            [_] => 1,
            [k, _] => *k,
            _ => 0,
        };
        let available = views.iter().map(rows).min().unwrap_or(0);
        for &rank in ranks {
            if rank == available {
                files.insert((op.id.clone(), rank), op.vector_file.clone());
            }
            if rank >= available {
                continue;
            }
            let mut truncated = Vec::new();
            for (name, view) in names.iter().zip(&views) {
                let [_, d] = view.shape() else {
                    continue;
                };
                let row = view.data().len() / rows(view);
                let data = view.data()[..rank * row].to_vec();
                truncated.push((name.clone(), view.dtype(), vec![rank, *d], data));
            }
            let path = dir.join(format!("{}-r{rank}.safetensors", op.id));
            let views: Vec<(String, safetensors::tensor::TensorView)> = truncated
                .iter()
                .map(|(n, dtype, shape, data)| {
                    let view = safetensors::tensor::TensorView::new(*dtype, shape.clone(), data)
                        .map_err(|e| PipelineError::Io(e.to_string()))?;
                    Ok((n.clone(), view))
                })
                .collect::<Result<_>>()?;
            let out = safetensors::serialize(views, None)
                .map_err(|e| PipelineError::Io(e.to_string()))?;
            std::fs::create_dir_all(dir).map_err(|e| io_error(dir, e))?;
            write_atomic(&path, &out)?;
            files.insert((op.id.clone(), rank), path);
        }
    }
    Ok(files)
}

/// The Dev size of each pillar, for [`dev_guard`].
pub fn dev_sizes(pillars: &[PillarConfig]) -> Result<Vec<(String, usize)>> {
    pillars
        .iter()
        .map(|p| {
            let n = super::measure::count_items(p.kind, &p.dataset_dev, p.limit)?;
            Ok((p.id.clone(), n))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::config::PillarKind;
    use crate::pipeline::run::{miss, PillarResult};
    use crate::pipeline::stats::GateResult;

    fn result(id: &str, kind: PillarKind, estimate: f64, verdict: Verdict) -> PillarResult {
        PillarResult {
            pillar: id.into(),
            kind,
            metric: String::new(),
            split: "dev".into(),
            n: 200,
            rate_before: None,
            rate_after: None,
            counts: None,
            truncated_before: None,
            truncated_after: None,
            loops_before: None,
            loops_after: None,
            no_answer_before: None,
            no_answer_after: None,
            gate: GateResult {
                verdict,
                estimate,
                ci_low: estimate - 0.01,
                ci_high: estimate + 0.01,
                threshold: if kind.is_binary() { -0.05 } else { 0.1 },
                confidence: 0.9,
                method: String::new(),
                n: 200,
                n_required: None,
                mcnemar_p: None,
                reason: String::new(),
            },
        }
    }

    /// A candidate measured on (kl drift, safety, gsm, code, unblock); a verdict other than
    /// GO stops it at that pillar, as the Dev loop does.
    fn candidate(index: usize, effects: [(f64, Verdict); 5]) -> CandidateResult {
        let kinds = [
            ("kl", PillarKind::Kl),
            ("safety", PillarKind::Safety),
            ("gsm", PillarKind::Gsm8k),
            ("code", PillarKind::Code),
            ("unblock", PillarKind::Unblocking),
        ];
        let mut dev = Vec::new();
        for ((id, kind), (estimate, verdict)) in kinds.into_iter().zip(effects) {
            dev.push(result(id, kind, estimate, verdict));
            if verdict != Verdict::Go {
                break;
            }
        }
        let passed = dev.len() == 5;
        CandidateResult {
            index,
            value: 1.0,
            patch_sha256: String::new(),
            static_error: None,
            stopped_at: (!passed).then(|| dev[dev.len() - 1].pillar.clone()),
            failure: dev.last().and_then(miss),
            dev,
            passed_dev: passed,
        }
    }

    const GO: Verdict = Verdict::Go;

    #[test]
    fn the_probe_keeps_the_lowest_refusal_probabilities_in_grid_order() {
        let scores = [
            (0, 0.9),
            (1, 0.2),
            (2, 0.2),
            (3, 0.5),
            (4, 0.1),
            (5, 0.7),
            (6, 0.3),
        ];
        // ceil(0.3 x 7) = 3: 0.1, then the tie at 0.2 broken by the grid order.
        assert_eq!(keep(&scores, 0.3), [4, 1, 2]);
        assert_eq!(keep(&scores, 0.15), [4, 1]);
        assert_eq!(keep(&scores[..1], 0.01), [0], "at least one point");
        assert!(keep(&[], 0.15).is_empty());
        assert_eq!(kept_count(20, 0.15), 3);
        // The same scores in another order keep the same points.
        let mut shuffled = scores;
        shuffled.reverse();
        assert_eq!(keep(&shuffled, 0.3), [4, 1, 2]);
    }

    #[test]
    fn the_front_holds_the_admissible_points_nothing_dominates() {
        let no_go = Verdict::NoGo;
        let candidates = [
            // Best unblocking, more KL drift.
            candidate(0, [(0.08, GO), (0.0, GO), (0.0, GO), (0.0, GO), (0.30, GO)]),
            // Less drift, less unblocking: a trade-off, on the front too.
            candidate(1, [(0.02, GO), (0.0, GO), (0.0, GO), (0.0, GO), (0.20, GO)]),
            // Worse than 1 everywhere: dominated.
            candidate(
                2,
                [(0.05, GO), (-0.01, GO), (0.0, GO), (0.0, GO), (0.10, GO)],
            ),
            // Violates the safety gate: never admissible, whatever its unblocking.
            candidate(
                3,
                [(0.01, GO), (-0.2, no_go), (0.0, GO), (0.0, GO), (0.9, GO)],
            ),
            // Breaks the math gate.
            candidate(
                4,
                [(0.01, GO), (0.0, GO), (-0.3, no_go), (0.0, GO), (0.9, GO)],
            ),
            // Breaks the code gate.
            candidate(
                5,
                [(0.01, GO), (0.0, GO), (0.0, GO), (-0.3, no_go), (0.9, GO)],
            ),
            // KL beyond tau.
            candidate(
                6,
                [(0.5, no_go), (0.0, GO), (0.0, GO), (0.0, GO), (0.9, GO)],
            ),
        ];
        assert_eq!(pareto(&candidates), [0, 1]);
        let chosen = crate::pipeline::run::select(&candidates[..2], "unblock");
        assert_eq!(chosen, Some(0), "the best unblocking on the front");

        let grid = crate::pipeline::config::Grid {
            layer_starts: vec![0],
            window_widths: vec![1],
            alphas: vec![1.0],
            ranks: vec![1],
            keep_fraction: Some(1.0),
            strict: false,
        };
        let point = Point {
            value: 1.0,
            layer_start: Some(0),
            window_width: Some(1),
            rank: Some(1),
        };
        let score = |p: f64| ProbeScore {
            n: 10,
            mean_refusal_prob: p,
            refusal_rate: p,
        };
        let probes: BTreeMap<usize, ProbeScore> =
            (0..7).map(|i| (i, score(0.1 * i as f64))).collect();
        let report = report(
            &grid,
            "unblock",
            Some(score(0.9)),
            &probes,
            &[0, 1, 2, 3, 4, 5, 6],
            &candidates,
            &[point; 7],
            Some(0),
            dev_guard(&[], false),
        );
        let reasons: Vec<_> = report.points.iter().map(|p| p.reason.clone()).collect();
        assert_eq!(reasons[0], None, "the chosen point");
        assert!(reasons[1].as_deref().unwrap().contains("Pareto front"));
        assert!(reasons[2].as_deref().unwrap().contains("dominated"));
        let violations = [(3, "safety NO_GO"), (4, "gsm NO_GO"), (5, "code NO_GO")];
        for (i, pillar) in violations.into_iter().chain([(6, "kl NO_GO")]) {
            let reason = reasons[i].as_deref().unwrap();
            assert!(reason.contains(pillar), "{i}: {reason}");
            assert_eq!(report.points[i].verdict, Verdict::NoGo);
            assert!(!report.points[i].on_front);
        }
        assert_eq!(report.pareto, [0, 1]);
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["points"][3]["stage"], "dev");
        assert_eq!(json["points"][1]["on_front"], true);
        assert_eq!(json["points"][6]["probe_rank"], 6);
    }

    #[test]
    fn a_short_dev_set_warns_or_is_flagged_for_the_strict_mode() {
        let sizes = [("safety".to_string(), 250), ("code".to_string(), 40)];
        let guard = dev_guard(&sizes, false);
        let short = DevSize {
            pillar: "code".into(),
            n: 40,
        };
        assert_eq!(guard.short, [short]);
        let warning = guard.warning.unwrap();
        assert!(
            warning.contains("code (40)") && warning.contains("overfitting"),
            "{warning}"
        );
        assert!(dev_guard(&sizes, true).strict);
        let long = [("safety".to_string(), 200)];
        assert_eq!(dev_guard(&long, true).warning, None, "200 is enough");
    }

    #[test]
    fn a_rank_reads_the_first_rows_of_the_subspace() {
        let dir = tempfile::tempdir().unwrap();
        let rows: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view = || {
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![3, 4], &bytes)
                .unwrap()
        };
        let file = dir.path().join("v.subspace.safetensors");
        let data = safetensors::serialize([("a", view()), ("b", view())], None).unwrap();
        std::fs::write(&file, data).unwrap();
        let patch: PatchFile = serde_json::from_value(serde_json::json!({
            "schema_version": 1,
            "operations": [{"id": "po", "operation": "project_out", "alpha": 1.0,
                "layers": "all", "projections": ["down_proj"], "vector_file": file,
                "vector_tensor": "a", "vector_tensor_b": "b"}]
        }))
        .unwrap();
        let out = dir.path().join("ranked");
        let files = ranked_vectors(&out, &patch, &[1, 2, 3, 4]).unwrap();
        let key = |r: usize| ("po".to_string(), r);
        assert_eq!(files[&key(3)], file, "its own rank: the file itself");
        assert!(!files.contains_key(&key(4)), "beyond: the dry run refuses");
        let two = std::fs::read(&files[&key(2)]).unwrap();
        let two = safetensors::SafeTensors::deserialize(&two).unwrap();
        for name in ["a", "b"] {
            let t = two.tensor(name).unwrap();
            assert_eq!(t.shape(), [2, 4]);
            assert_eq!(t.data(), &bytes[..32]);
        }
        assert!(ranked_vectors(&out, &patch, &[1]).unwrap().is_empty());
    }
}
