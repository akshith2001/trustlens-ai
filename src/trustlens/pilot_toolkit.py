"""Tools for running and analysing the TrustLens human-factors pilot.

``trustlens-pilot-survey`` writes one self-contained HTML file. It needs no
server, sends nothing over the network and collects no names, emails or
financial data. Each participant downloads their own CSV at the end and hands
it to the facilitator.

``trustlens-pilot-analysis`` reads those CSVs and writes **aggregate-only**
results. It never writes participant-level rows. Responses whose participant
code starts with ``SIM-`` are simulated; any report containing them is labelled
as a demonstration and must not be presented as study evidence.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import comb, isfinite
from pathlib import Path

import numpy as np

from trustlens.human_factors import (
    ACTIONS,
    ARMS,
    Vignette,
    load_vignettes,
    render_vignette,
    score_action,
)
from trustlens.uncertainty import wilson_interval

DEFAULT_VIGNETTES = Path("data/pilot_vignettes.json")
DEFAULT_SURVEY = Path("docs/pilot/trustlens_pilot_survey.html")
DEFAULT_ANALYSIS = Path("reports/Pilot_Analysis.md")
SIMULATED_PREFIX = "SIM-"
RESPONSE_FIELDS = (
    "participant_code",
    "arm",
    "vignette_id",
    "selected_action",
    "confidence",
    "seconds",
)
ACTION_LABELS = {
    "continue_with_monitoring": "Continue the workflow with monitoring",
    "human_review_required": "Send for documented human review",
    "pause_and_investigate": "Pause and investigate before any use",
}


# --------------------------------------------------------------------- survey
def build_survey_html(vignettes: tuple[Vignette, ...]) -> str:
    """Return a single offline HTML survey covering all three arms."""

    rendered = {
        arm: [render_vignette(v, arm) for v in vignettes] for arm in sorted(ARMS)
    }
    feedback = {
        v.vignette_id: render_vignette(v, "contract", reveal_directive=True)[
            "evidence_contract"
        ]["required_action"]
        for v in vignettes
    }
    data = json.dumps(
        {"arms": rendered, "feedback": feedback, "actions": ACTION_LABELS}
    ).replace("</", "<\\/")
    return _SURVEY_TEMPLATE.replace("__DATA__", data).replace(
        "__FIELDS__", html.escape(",".join(RESPONSE_FIELDS))
    )


_SURVEY_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TrustLens usability pilot</title>
<style>
  :root { --ink:#1d2433; --muted:#5b6475; --line:#d9dde5; --accent:#1f6feb; }
  * { box-sizing: border-box; }
  body { margin:0; font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;
         color:var(--ink); background:#f6f7f9; }
  main { max-width:720px; margin:0 auto; padding:32px 20px 64px; }
  .card { background:#fff; border:1px solid var(--line); border-radius:10px;
          padding:24px; margin-bottom:16px; }
  h1 { font-size:24px; margin:0 0 8px; } h2 { font-size:19px; margin:0 0 12px; }
  .muted { color:var(--muted); font-size:14px; }
  .prob { font-size:28px; font-weight:600; }
  dl { margin:12px 0 0; } dt { font-weight:600; margin-top:10px; }
  dd { margin:2px 0 0; }
  label.opt { display:block; border:1px solid var(--line); border-radius:8px;
              padding:10px 12px; margin:8px 0; cursor:pointer; }
  label.opt:has(input:checked) { border-color:var(--accent); background:#eef4ff; }
  button { font:inherit; background:var(--accent); color:#fff; border:0;
           border-radius:8px; padding:10px 18px; cursor:pointer; }
  button:disabled { opacity:.45; cursor:default; }
  .bar { height:6px; background:var(--line); border-radius:3px; margin-bottom:16px; }
  .bar > div { height:100%; background:var(--accent); border-radius:3px; }
  .hidden { display:none; }
</style>
</head>
<body>
<main>
  <section id="consent" class="card">
    <h1>TrustLens usability pilot</h1>
    <p>You will see 15 <strong>fictional</strong> cases where a computer model
    produced a risk signal. For each one, choose what should happen next. There
    are no real people, loans or decisions involved.</p>
    <p>No names, emails or personal data are collected. Your answers stay in
    this browser until you download them at the end. You can stop at any time,
    and nothing is saved if you close the page.</p>
    <p class="muted">This is a small usability pilot to improve the study
    materials. It is not a test of you.</p>
    <label class="opt"><input type="checkbox" id="agree"> I am 18 or over and
    agree to take part.</label>
    <button id="start" disabled>Start</button>
  </section>

  <section id="task" class="hidden">
    <div class="bar"><div id="progress"></div></div>
    <div class="card" id="case"></div>
    <div class="card">
      <h2>What should happen next?</h2>
      <div id="options"></div>
      <p style="margin-top:16px"><strong>How confident are you?</strong></p>
      <div id="confidence"></div>
      <p style="margin-top:16px"><button id="submit" disabled>Submit answer</button></p>
    </div>
  </section>

  <section id="feedback" class="card hidden">
    <h2>Governance guidance for this case</h2>
    <p id="feedbackText"></p>
    <button id="next">Next case</button>
  </section>

  <section id="done" class="card hidden">
    <h1>Thank you</h1>
    <p>Please download your answers and send the file to the facilitator. The
    file contains a random code, the version you saw, and your answers only.</p>
    <button id="download">Download my answers (CSV)</button>
    <p class="muted" id="code"></p>
  </section>
</main>
<script>
const DATA = __DATA__;
const FIELDS = "__FIELDS__".split(",");
const params = new URLSearchParams(location.search);
const armNames = Object.keys(DATA.arms);
const arm = armNames.includes(params.get("arm")) ? params.get("arm")
  : armNames[crypto.getRandomValues(new Uint32Array(1))[0] % armNames.length];
const code = "P-" + Array.from(crypto.getRandomValues(new Uint8Array(4)))
  .map(b => b.toString(16).padStart(2, "0")).join("").toUpperCase();
const cases = DATA.arms[arm].slice();
for (let i = cases.length - 1; i > 0; i--) {
  const j = crypto.getRandomValues(new Uint32Array(1))[0] % (i + 1);
  [cases[i], cases[j]] = [cases[j], cases[i]];
}
const rows = []; let index = 0; let shownAt = 0;
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pretty = k => k.replace(/_/g, " ").replace(/^./, c => c.toUpperCase());

$("agree").onchange = e => { $("start").disabled = !e.target.checked; };
$("start").onclick = () => { $("consent").classList.add("hidden"); show(); };

function show() {
  const c = cases[index];
  $("progress").style.width = (100 * index / cases.length) + "%";
  let body = `<p class="muted">Case ${index + 1} of ${cases.length}</p>
    <h2>${esc(c.title)}</h2>
    <p class="muted">Model's estimated chance of higher risk</p>
    <p class="prob">${Math.round(c.probability * 100)}%</p>
    <p>Model signal: <strong>${c.predicted_class === "higher_risk_warning"
      ? "Higher-risk warning" : "Lower-risk signal"}</strong></p>`;
  if (c.explanation) body += `<dl><dt>Why the model says this</dt>` +
    c.explanation.map(x => `<dd>• ${esc(x)}</dd>`).join("") + `</dl>`;
  if (c.evidence_contract) body += `<dl>` + Object.entries(c.evidence_contract)
    .map(([k, v]) => `<dt>${esc(pretty(k))}</dt><dd>${esc(v)}</dd>`).join("") + `</dl>`;
  $("case").innerHTML = body;
  $("options").innerHTML = Object.entries(DATA.actions).map(([k, v]) =>
    `<label class="opt"><input type="radio" name="action" value="${k}"> ${esc(v)}</label>`).join("");
  $("confidence").innerHTML = [1,2,3,4,5].map(n =>
    `<label class="opt" style="display:inline-block;margin-right:6px"><input type="radio" name="conf" value="${n}"> ${n}</label>`).join("") +
    `<p class="muted">1 = guessing, 5 = certain</p>`;
  document.querySelectorAll("input[name=action],input[name=conf]").forEach(el =>
    el.onchange = () => { $("submit").disabled = !(pick("action") && pick("conf")); });
  $("submit").disabled = true;
  $("task").classList.remove("hidden"); $("feedback").classList.add("hidden");
  shownAt = performance.now(); window.scrollTo(0, 0);
}
function pick(name) { const el = document.querySelector(`input[name=${name}]:checked`); return el && el.value; }
$("submit").onclick = () => {
  const c = cases[index];
  rows.push({participant_code: code, arm, vignette_id: c.id, selected_action: pick("action"),
             confidence: pick("conf"), seconds: ((performance.now() - shownAt) / 1000).toFixed(1)});
  $("task").classList.add("hidden");
  $("feedbackText").textContent = DATA.feedback[c.id];
  $("feedback").classList.remove("hidden"); window.scrollTo(0, 0);
};
$("next").onclick = () => {
  index += 1;
  if (index < cases.length) { show(); return; }
  $("feedback").classList.add("hidden"); $("done").classList.remove("hidden");
  $("code").textContent = "Your anonymous code: " + code;
};
$("download").onclick = () => {
  const csv = [FIELDS.join(",")].concat(rows.map(r => FIELDS.map(f => r[f]).join(","))).join("\\n");
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([csv + "\\n"], {type: "text/csv"}));
  link.download = `trustlens_pilot_${code}.csv`; link.click();
};
</script>
</body>
</html>
"""


# ------------------------------------------------------------------- analysis
@dataclass(frozen=True)
class Response:
    participant_code: str
    arm: str
    vignette_id: str
    selected_action: str
    confidence: int
    seconds: float


def read_responses(paths: list[Path], vignette_ids: set[str]) -> list[Response]:
    """Read and validate response CSVs from the survey."""

    responses: list[Response] = []
    seen: set[tuple[str, str]] = set()
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != RESPONSE_FIELDS:
                raise ValueError(f"{path.name}: unexpected columns")
            for row in reader:
                if row["arm"] not in ARMS:
                    raise ValueError(f"{path.name}: unknown arm {row['arm']!r}")
                if row["vignette_id"] not in vignette_ids:
                    raise ValueError(f"{path.name}: unknown vignette")
                if row["selected_action"] not in ACTIONS:
                    raise ValueError(f"{path.name}: unknown action")
                confidence = int(row["confidence"])
                if not 1 <= confidence <= 5:
                    raise ValueError(f"{path.name}: confidence must be 1-5")
                participant_code = row["participant_code"]
                if not participant_code or not participant_code.strip():
                    raise ValueError(f"{path.name}: participant code is required")
                seconds = float(row["seconds"])
                if not isfinite(seconds) or seconds < 0:
                    raise ValueError(
                        f"{path.name}: seconds must be finite and non-negative"
                    )
                key = (participant_code, row["vignette_id"])
                if key in seen:
                    raise ValueError(f"{path.name}: duplicate response")
                seen.add(key)
                responses.append(
                    Response(
                        participant_code=row["participant_code"],
                        arm=row["arm"],
                        vignette_id=row["vignette_id"],
                        selected_action=row["selected_action"],
                        confidence=confidence,
                        seconds=seconds,
                    )
                )
    arms_by_participant: dict[str, set[str]] = defaultdict(set)
    for response in responses:
        arms_by_participant[response.participant_code].add(response.arm)
    if any(len(arms) > 1 for arms in arms_by_participant.values()):
        raise ValueError("a participant appears in more than one arm")
    return responses


def _permutation_p_value(a: list[float], b: list[float], limit: int = 20_000) -> float:
    """Two-sided exact (or Monte Carlo) permutation test on participant means."""

    pooled = np.array(a + b, dtype=float)
    observed = abs(np.mean(a) - np.mean(b))
    n_a = len(a)
    if comb(len(pooled), n_a) <= limit:
        splits = combinations(range(len(pooled)), n_a)
        diffs = []
        for split in splits:
            mask = np.zeros(len(pooled), dtype=bool)
            mask[list(split)] = True
            diffs.append(abs(pooled[mask].mean() - pooled[~mask].mean()))
        diffs = np.array(diffs)
        return float(np.mean(diffs >= observed - 1e-12))
    generator = np.random.default_rng(0)
    count = 0
    for _ in range(limit):
        generator.shuffle(pooled)
        count += abs(pooled[:n_a].mean() - pooled[n_a:].mean()) >= observed - 1e-12
    return float((count + 1) / (limit + 1))


def analyse(
    responses: list[Response], vignettes: tuple[Vignette, ...]
) -> dict[str, object]:
    """Return aggregate-only pilot results."""

    by_id = {v.vignette_id: v for v in vignettes}
    participants: dict[str, list[Response]] = defaultdict(list)
    for response in responses:
        participants[response.participant_code].append(response)
    simulated = any(code.startswith(SIMULATED_PREFIX) for code in participants)

    arms: dict[str, dict[str, object]] = {}
    participant_accuracy: dict[str, list[float]] = defaultdict(list)
    for rows in participants.values():
        scores = [score_action(by_id[r.vignette_id], r.selected_action) for r in rows]
        participant_accuracy[rows[0].arm].append(
            float(np.mean([s["correct"] for s in scores]))
        )
    for arm in sorted(ARMS):
        rows = [r for r in responses if r.arm == arm]
        if not rows:
            arms[arm] = {"participants": 0}
            continue
        scores = [score_action(by_id[r.vignette_id], r.selected_action) for r in rows]
        correct = sum(s["correct"] for s in scores)
        critical = sum(s["critical_error"] for s in scores)
        by_category: dict[str, list[bool]] = defaultdict(list)
        for row, score in zip(rows, scores, strict=True):
            by_category[by_id[row.vignette_id].category].append(score["correct"])
        interval = wilson_interval(correct, len(rows))
        arms[arm] = {
            "participants": len(participant_accuracy[arm]),
            "responses": len(rows),
            "accuracy": round(correct / len(rows), 4),
            "accuracy_wilson_ci95_unclustered": [
                round(interval.lower, 4),
                round(interval.upper, 4),
            ],
            "critical_errors": critical,
            "mean_confidence": round(float(np.mean([r.confidence for r in rows])), 3),
            "median_seconds": round(float(np.median([r.seconds for r in rows])), 1),
            "accuracy_by_category": {
                category: round(float(np.mean(values)), 4)
                for category, values in sorted(by_category.items())
            },
        }
    comparisons = {}
    for challenger, baseline in (("contract", "score"), ("contract", "explain")):
        a, b = participant_accuracy[challenger], participant_accuracy[baseline]
        if len(a) >= 2 and len(b) >= 2:
            comparisons[f"{challenger}_vs_{baseline}"] = {
                "participant_mean_difference": round(float(np.mean(a) - np.mean(b)), 4),
                "permutation_p_value": round(_permutation_p_value(a, b), 4),
            }
    return {
        "status": "simulated_demonstration" if simulated else "pilot_responses",
        "participants": len(participants),
        "arms": arms,
        "comparisons": comparisons,
        "notes": [
            "Pilot only: not powered to establish efficacy.",
            "Wilson intervals ignore clustering of responses within participants.",
            "Aggregate results only; participant-level data are never written.",
        ],
    }


def build_analysis_report(result: dict[str, object]) -> str:
    lines = ["# TrustLens Pilot Analysis", ""]
    if result["status"] == "simulated_demonstration":
        lines += [
            "> **SIMULATED DEMONSTRATION.** These responses were generated by "
            "software to test the analysis pipeline. They are not study data "
            "and must not be cited as evidence.",
            "",
        ]
    lines += [
        f"Participants: {result['participants']}.",
        "",
        "| Arm | Participants | Responses | Appropriate-action accuracy | "
        "95% CI (unclustered) | Critical errors | Mean confidence | "
        "Median seconds |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for arm, entry in result["arms"].items():
        if not entry["participants"]:
            lines.append(f"| {arm} | 0 | 0 | – | – | – | – | – |")
            continue
        low, high = entry["accuracy_wilson_ci95_unclustered"]
        lines.append(
            f"| {arm} | {entry['participants']} | {entry['responses']} | "
            f"{entry['accuracy']:.3f} | [{low:.3f}, {high:.3f}] | "
            f"{entry['critical_errors']} | {entry['mean_confidence']:.2f} | "
            f"{entry['median_seconds']:.1f} |"
        )
    if result["comparisons"]:
        lines += [
            "",
            "| Comparison | Difference in participant accuracy | Permutation p-value |",
            "|---|---:|---:|",
        ]
        for name, entry in result["comparisons"].items():
            lines.append(
                f"| {name.replace('_', ' ')} | "
                f"{entry['participant_mean_difference']:+.3f} | "
                f"{entry['permutation_p_value']:.3f} |"
            )
    lines += ["", "## Notes", ""] + [f"- {note}" for note in result["notes"]] + [""]
    return "\n".join(lines)


def simulate_responses(
    vignettes: tuple[Vignette, ...], per_arm: int, seed: int = 0
) -> list[dict[str, str]]:
    """Generate clearly labelled fake responses for testing the pipeline only."""

    generator = np.random.default_rng(seed)
    accuracy = {"score": 0.5, "explain": 0.6, "contract": 0.75}
    rows = []
    for arm in sorted(ARMS):
        for number in range(per_arm):
            code = f"{SIMULATED_PREFIX}{arm[:2].upper()}{number:02d}"
            for vignette in vignettes:
                if generator.random() < accuracy[arm]:
                    action = vignette.expected_action
                else:
                    action = str(
                        generator.choice(sorted(ACTIONS - {vignette.expected_action}))
                    )
                rows.append(
                    {
                        "participant_code": code,
                        "arm": arm,
                        "vignette_id": vignette.vignette_id,
                        "selected_action": action,
                        "confidence": str(int(generator.integers(1, 6))),
                        "seconds": f"{generator.uniform(8, 40):.1f}",
                    }
                )
    return rows


def write_csv(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESPONSE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def survey_main() -> None:
    parser = argparse.ArgumentParser(description="Build the offline pilot survey")
    parser.add_argument("--vignettes", type=Path, default=DEFAULT_VIGNETTES)
    parser.add_argument("--output", type=Path, default=DEFAULT_SURVEY)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        build_survey_html(load_vignettes(args.vignettes)), encoding="utf-8"
    )
    print(f"Wrote survey to {args.output}")


def analysis_main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate-only analysis of pilot responses"
    )
    parser.add_argument("responses", nargs="*", type=Path)
    parser.add_argument("--vignettes", type=Path, default=DEFAULT_VIGNETTES)
    parser.add_argument("--report", type=Path, default=DEFAULT_ANALYSIS)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument(
        "--simulate",
        type=int,
        default=0,
        metavar="N",
        help="Analyse N simulated participants per arm (pipeline test only)",
    )
    args = parser.parse_args()
    vignettes = load_vignettes(args.vignettes)
    paths = list(args.responses)
    if args.simulate:
        simulated = args.report.parent / "simulated_pilot_responses.csv"
        write_csv(simulate_responses(vignettes, args.simulate), simulated)
        paths.append(simulated)
    if not paths:
        raise SystemExit("provide response CSV files or --simulate N")
    responses = read_responses(paths, {v.vignette_id for v in vignettes})
    result = analyse(responses, vignettes)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(build_analysis_report(result), encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote aggregate pilot analysis to {args.report}")
