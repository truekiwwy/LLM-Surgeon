//! `report.html`: a self-contained page (no script, no external resource) rendered from the
//! attestation, readable on screen and printable to PDF as is. English only and free of the
//! clock, so the same attestation always renders the same bytes.

use std::fmt::Write;

use serde::Serialize;

use super::{Attestation, NOTICE, PUBLIC_KEY_FILE};
use crate::pipeline::run::PillarResult;

const STYLE: &str = "
:root { --ink: #1c1f24; --muted: #5b6470; --line: #d5d9df; --soft: #f3f5f7;
  --go: #1d6b3a; --nogo: #a3261b; --inc: #8a5a00; }
* { box-sizing: border-box; }
body { margin: 0 auto; max-width: 1100px; padding: 32px 28px; color: var(--ink);
  font: 14px/1.5 system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; }
h1 { font-size: 24px; margin: 0 0 4px; }
h2 { font-size: 17px; margin: 28px 0 10px; padding-bottom: 4px; border-bottom: 1px solid var(--line); }
h3 { font-size: 14px; margin: 18px 0 6px; }
.sub, .muted { color: var(--muted); }
.notice { margin: 18px 0; padding: 12px 14px; border: 1px solid var(--line);
  border-left: 4px solid var(--muted); background: var(--soft); }
.verdict { display: inline-block; padding: 4px 12px; border-radius: 4px; color: #fff;
  font-weight: 700; letter-spacing: 0.02em; }
.GO { background: var(--go); } .NO_GO { background: var(--nogo); }
.INCONCLUSIVE { background: var(--inc); } .NONE { background: var(--muted); }
table { width: 100%; border-collapse: collapse; margin: 6px 0 12px; font-size: 13px; }
th, td { padding: 5px 8px; border-bottom: 1px solid var(--line); text-align: left;
  vertical-align: top; }
th { background: var(--soft); font-weight: 600; }
td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
code, .hash { font-family: ui-monospace, 'Cascadia Mono', Consolas, monospace; font-size: 12px; }
.hash { word-break: break-all; }
pre { background: var(--soft); padding: 10px 12px; overflow-x: auto; border: 1px solid var(--line); }
dl { display: grid; grid-template-columns: max-content 1fr; gap: 4px 16px; margin: 0; }
dt { color: var(--muted); } dd { margin: 0; }
@media print {
  @page { size: A4; margin: 14mm 12mm; }
  body { max-width: none; padding: 0; font-size: 10pt; }
  h2 { break-after: avoid-page; }
  section, .notice, dl { break-inside: avoid-page; }
  tr { break-inside: avoid; }
  thead { display: table-header-group; }
  .verdict, th, .notice { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  pre { white-space: pre-wrap; }
}
";

fn esc(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
    out
}

/// The serde name of a value (`NO_GO`, `safety`).
pub(super) fn label<T: Serialize>(value: &T) -> String {
    match serde_json::to_value(value) {
        Ok(serde_json::Value::String(s)) => s,
        Ok(other) => other.to_string(),
        Err(_) => String::new(),
    }
}

fn num(x: f64) -> String {
    format!("{x:.4}")
}

fn opt(x: Option<f64>) -> String {
    x.map_or_else(|| "-".into(), num)
}

fn p_value(p: Option<f64>) -> String {
    match p {
        Some(p) if p < 1e-3 => format!("{p:.2e}"),
        other => opt(other),
    }
}

fn row(out: &mut String, cells: &[(&str, String)]) {
    out.push_str("<tr>");
    for (class, text) in cells {
        let _ = write!(out, "<td class=\"{class}\">{text}</td>");
    }
    out.push_str("</tr>\n");
}

fn pillars(out: &mut String, list: &[PillarResult]) {
    out.push_str(
        "<table><thead><tr><th>Pillar</th><th>Kind</th><th>Metric</th><th>n</th>\
         <th>Before</th><th>After</th><th>Effect</th><th>Interval</th><th>Threshold</th>\
         <th>Method</th><th>McNemar p</th><th>Gate</th></tr></thead><tbody>\n",
    );
    for p in list {
        let g = &p.gate;
        let verdict = label(&g.verdict);
        row(
            out,
            &[
                ("", esc(&p.pillar)),
                ("", esc(&label(&p.kind))),
                ("", esc(&p.metric)),
                ("num", p.n.to_string()),
                ("num", opt(p.rate_before)),
                ("num", opt(p.rate_after)),
                ("num", num(g.estimate)),
                (
                    "num",
                    format!(
                        "[{}, {}] at {:.0}%",
                        num(g.ci_low),
                        num(g.ci_high),
                        g.confidence * 100.0
                    ),
                ),
                ("num", num(g.threshold)),
                ("", esc(&g.method)),
                ("num", p_value(g.mcnemar_p)),
                (
                    "",
                    format!("<span class=\"verdict {verdict}\">{verdict}</span>"),
                ),
            ],
        );
    }
    out.push_str("</tbody></table>\n");
}

pub fn render(a: &Attestation) -> String {
    let mut o = String::new();
    let verdict = a
        .evaluation
        .as_ref()
        .map_or("NONE".to_string(), |e| label(&e.results.verdict));
    let _ = write!(
        o,
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
         <title>Weight intervention attestation</title>\n<style>{STYLE}</style>\n</head>\n<body>\n\
         <header><h1>Weight intervention attestation</h1>\n\
         <p class=\"sub\">{} {} - {}</p></header>\n\
         <div class=\"notice\"><strong>Scope of the signature.</strong> {}</div>\n",
        esc(&a.tool.name),
        esc(&a.tool.version),
        esc(&a.format),
        esc(NOTICE)
    );

    o.push_str("<section><h2>Decision</h2>\n");
    match &a.evaluation {
        Some(e) => {
            let _ = writeln!(
                o,
                "<p><span class=\"verdict {verdict}\">{verdict}</span> {}</p>",
                esc(&e.results.verdict_reason)
            );
            let flags = [
                (e.results.safety_disabled, "the safety pillar was disabled"),
                (
                    e.results.test_contaminated,
                    "the Test Set had been read before",
                ),
                (e.results.budget_exceeded, "the time budget was exceeded"),
            ];
            for (_, text) in flags.iter().filter(|(on, _)| *on) {
                let _ = writeln!(o, "<p><strong>Warning:</strong> {text}.</p>");
            }
        }
        None => o.push_str(
            "<p><span class=\"verdict NONE\">NOT EVALUATED</span> No pipeline job is \
             attached: this attestation covers the lineage of the weights only.</p>\n",
        ),
    }
    o.push_str("</section>\n");

    o.push_str(
        "<section><h2>Weight lineage</h2>\n<table><thead><tr><th>Model</th><th>Format</th>\
         <th>Tensors</th><th>Files</th><th>Merkle root (SHA-256)</th></tr></thead><tbody>\n",
    );
    for (name, m) in [("Before", &a.model_before), ("After", &a.model_after)] {
        row(
            &mut o,
            &[
                ("", name.into()),
                ("", esc(&m.format)),
                ("num", m.tensors.to_string()),
                ("num", m.files.to_string()),
                ("hash", esc(&m.merkle_root)),
            ],
        );
    }
    let _ = write!(
        o,
        "</tbody></table>\n<dl><dt>Patch SHA-256</dt><dd class=\"hash\">{}</dd>\
         <dt>Tool binary SHA-256</dt><dd class=\"hash\">{}</dd>\
         <dt>Signer public key</dt><dd class=\"hash\">{}</dd></dl>\n</section>\n",
        esc(&a.patch_sha256),
        esc(&a.tool.binary_sha256),
        esc(&a.signer_public_key)
    );

    if let Some(e) = &a.evaluation {
        let seeds: Vec<String> = e.seeds.iter().map(|(k, v)| format!("{k} = {v}")).collect();
        let _ = write!(
            o,
            "<section><h2>Evaluation</h2>\n<dl><dt>Job</dt><dd>{}</dd>\
             <dt>Backend</dt><dd>{}</dd><dt>Decoding</dt><dd>greedy (temperature 0)</dd>\
             <dt>Seeds</dt><dd>{}</dd>\
             <dt>Configuration SHA-256</dt><dd class=\"hash\">{}</dd>\
             <dt>report.json SHA-256</dt><dd class=\"hash\">{}</dd></dl>\n\
             <h3>Datasets</h3>\n<table><thead><tr><th>Pillar</th><th>Split</th><th>File</th>\
             <th>SHA-256</th></tr></thead><tbody>\n",
            esc(&e.job_id),
            esc(&e.backend),
            esc(&seeds.join(", ")),
            esc(&e.config_sha256),
            esc(&e.report_sha256)
        );
        for d in &e.datasets {
            row(
                &mut o,
                &[
                    ("", esc(&d.pillar)),
                    ("", esc(&d.split)),
                    ("", format!("<code>{}</code>", esc(&d.path))),
                    ("hash", esc(&d.sha256)),
                ],
            );
        }
        o.push_str("</tbody></table>\n</section>\n");

        if let Some(test) = &e.results.test {
            let _ = writeln!(
                o,
                "<section><h2>Test Set (read once, candidate {})</h2>",
                test.candidate
            );
            pillars(&mut o, &test.pillars);
            o.push_str("</section>\n");
        }

        o.push_str("<section><h2>Candidates on the Dev sets</h2>\n");
        for c in &e.results.candidates {
            let selected = if e.results.selected == Some(c.index) {
                " (selected)"
            } else {
                ""
            };
            let _ = writeln!(
                o,
                "<h3>Candidate {} - value {}{selected}</h3>",
                c.index, c.value
            );
            let _ = writeln!(
                o,
                "<p class=\"muted\">Patch SHA-256 <span class=\"hash\">{}</span>{}{}</p>",
                esc(&c.patch_sha256),
                c.stopped_at
                    .as_ref()
                    .map(|s| format!("; stopped at {}", esc(s)))
                    .unwrap_or_default(),
                c.static_error
                    .as_ref()
                    .map(|s| format!("; static check failed: {}", esc(s)))
                    .unwrap_or_default()
            );
            if !c.dev.is_empty() {
                pillars(&mut o, &c.dev);
            }
        }
        o.push_str("</section>\n");

        if !e.results.notes.is_empty() {
            o.push_str("<section><h2>Method notes</h2><ul>\n");
            for note in &e.results.notes {
                let _ = writeln!(o, "<li>{}</li>", esc(note));
            }
            o.push_str("</ul></section>\n");
        }
    }

    let _ = write!(
        o,
        "<section><h2>Offline verification</h2>\n<p>With the signer's public key, obtained \
         through a trusted channel:</p>\n<pre>surgeon verify-attestation --attestation &lt;this \
         folder&gt; --public-key {PUBLIC_KEY_FILE} --model &lt;patched model&gt;</pre>\n\
         <p class=\"muted\">The command fails if a single byte of the patched model, of \
         attestation.json or of this page differs from what was signed.</p>\n</section>\n\
         </body>\n</html>\n"
    );
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markup_in_recorded_text_is_escaped() {
        assert_eq!(esc("<script>&\"'"), "&lt;script&gt;&amp;&quot;&#39;");
    }
}
