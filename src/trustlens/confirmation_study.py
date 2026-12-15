"""Preregistered confirmation of the v0.5.1 routing findings.

See ``docs/preregistration_confirmation.md``. Datasets, primary models, seeds,
eligibility and decision rules are fixed here and in that document.
"""

from __future__ import annotations

import argparse
import json
import platform
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits, make_classification

from trustlens.routing_experiment import (
    CONDITIONS,
    PRIMARY_BUDGET,
    PRIMARY_MODELS,
    RoutingDataset,
    _capture_stat,
    _fmt_capture,
    _fmt_interval,
    _repeat_interval,
    error_capture,
    run_repeat,
)

SCHEMA_VERSION = "1.0"
DEFAULT_OUTPUT = Path("results/confirmation_study.json")
DEFAULT_REPORT = Path("reports/Confirmation_Study_Report.md")
SEED_OFFSET = 542
MIN_ERRORS_PER_REPEAT = 20
CHALLENGERS = ("governance_composite", "ood_gate_then_confidence", "learned_router")
HYPOTHESES = {
    "H1": "The equal-weight composite routes fewer errors than confidence",
    "H2": "The OOD-first gate routes fewer errors than confidence",
    "H3": "The learned router is not clearly better than confidence",
    "H4": "H1 holds for every primary model, not just the forest",
}


def _load_digits_compat():
    # The upstream loader assigns ndarray.shape under NumPy 2.5.
    # Scope this compatibility exception to that specific loader warning.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Setting the shape on a NumPy array has been deprecated",
            category=DeprecationWarning,
            module=r"sklearn\.datasets\._base",
        )
        return load_digits()


def confirmation_datasets() -> list[RoutingDataset]:
    """Datasets declared in the preregistration; none were used in v0.5.x."""

    imbalanced = make_classification(
        n_samples=4_000,
        n_features=16,
        n_informative=6,
        n_redundant=3,
        weights=[0.8],
        flip_y=0.04,
        class_sep=0.7,
        random_state=2027,
    )
    nonlinear = make_classification(
        n_samples=4_000,
        n_features=10,
        n_informative=5,
        n_redundant=2,
        n_clusters_per_class=4,
        flip_y=0.02,
        class_sep=0.5,
        random_state=2028,
    )
    digits = _load_digits_compat()
    return [
        RoutingDataset(
            "synthetic_confirm_imbalanced",
            *imbalanced,
            0.5,
            "4,000 synthetic records, 20% positive class",
        ),
        RoutingDataset(
            "synthetic_confirm_nonlinear",
            *nonlinear,
            0.5,
            "4,000 synthetic records, four clusters per class",
        ),
        RoutingDataset(
            "digits_odd_vs_even",
            digits.data,
            (digits.target % 2).astype(int),
            0.5,
            "1,797 real handwritten digits; odd vs even",
        ),
    ]


def _verdict(interval: list[float] | None) -> str:
    if not interval or not all(np.isfinite(interval)):
        return "unavailable"
    low, high = interval
    if high < 0:
        return "worse"
    if low > 0:
        return "better"
    return "no clear difference"


def evaluate_cell(
    dataset: RoutingDataset,
    condition: str,
    model: str,
    repeats: int,
    seed_offset: int = SEED_OFFSET,
) -> dict[str, object]:
    outcomes = [
        run_repeat(dataset, condition, seed_offset + repeat, primary_model=model)
        for repeat in range(repeats)
    ]

    def capture(outcome, name: str) -> float:
        return error_capture(outcome.errors, outcome.scores[name], PRIMARY_BUDGET)

    test_error_counts = [int(o.errors.sum()) for o in outcomes]
    mean_errors = float(np.mean(test_error_counts))
    cell: dict[str, object] = {
        "dataset": dataset.name,
        "condition": condition,
        "primary_model": model,
        "mean_test_errors": round(mean_errors, 2),
        "eligible": mean_errors >= MIN_ERRORS_PER_REPEAT
        and sum(count > 0 for count in test_error_counts) >= 2,
        "primary_balanced_accuracy": round(
            float(np.mean([o.test_balanced_accuracy for o in outcomes])), 6
        ),
        "confidence_capture": _capture_stat(
            [capture(o, "confidence_only") for o in outcomes]
        ),
    }
    for name in CHALLENGERS:
        differences = [
            capture(o, name) - capture(o, "confidence_only") for o in outcomes
        ]
        interval = _repeat_interval(differences)
        cell[name] = {
            "difference": _capture_stat(differences),
            "ci95": interval,
            "verdict": _verdict(interval),
        }
    return cell


def _counts(cells: list[dict[str, object]], router: str) -> dict[str, int]:
    counts = {"better": 0, "worse": 0, "no clear difference": 0}
    for cell in cells:
        counts[cell[router]["verdict"]] += 1
    return counts


def _harm_rule(counts: dict[str, int]) -> bool:
    total = sum(counts.values())
    return total > 0 and counts["worse"] > total / 2 and counts["better"] == 0


def decide(cells: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    """Apply the preregistered decision rules to eligible cells."""

    eligible = [cell for cell in cells if cell["eligible"]]
    composite = _counts(eligible, "governance_composite")
    gate = _counts(eligible, "ood_gate_then_confidence")
    learned = _counts(eligible, "learned_router")
    per_model = {
        model: _counts(
            [c for c in eligible if c["primary_model"] == model],
            "governance_composite",
        )
        for model in PRIMARY_MODELS
    }
    total = len(eligible)
    return {
        "H1": {"counts": composite, "confirmed": _harm_rule(composite)},
        "H2": {"counts": gate, "confirmed": _harm_rule(gate)},
        "H3": {
            "counts": learned,
            "confirmed": total > 0 and learned["better"] <= 0.10 * total,
        },
        "H4": {
            "counts_by_model": per_model,
            "confirmed": all(_harm_rule(counts) for counts in per_model.values()),
        },
    }


def run_confirmation_study(
    *,
    repeats: int = 10,
    datasets: list[RoutingDataset] | None = None,
    models: tuple[str, ...] = PRIMARY_MODELS,
) -> dict[str, object]:
    if repeats < 2:
        raise ValueError("repeats must be at least 2")
    selected = datasets if datasets is not None else confirmation_datasets()
    cells = [
        evaluate_cell(dataset, condition, model, repeats)
        for dataset in selected
        for model in models
        for condition in CONDITIONS
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "preregistration": "docs/preregistration_confirmation.md",
        "hypotheses": HYPOTHESES,
        "primary_budget": PRIMARY_BUDGET,
        "repeats": repeats,
        "seeds": [SEED_OFFSET + repeat for repeat in range(repeats)],
        "min_errors_per_repeat": MIN_ERRORS_PER_REPEAT,
        "python_version": platform.python_version(),
        "dependency_versions": {
            package: version(package) for package in ("numpy", "scikit-learn")
        },
        "cells": cells,
        "decisions": decide(cells),
        "deviations": [],
    }


def build_report(payload: dict[str, object]) -> str:
    decisions = payload["decisions"]
    lines = [
        "# Confirmation Study: Routing Findings on Unseen Data",
        "",
        "Preregistered in "
        f"[`{payload['preregistration']}`](../{payload['preregistration']}) "
        "before this run. Retrospective routing evidence only; it says nothing "
        "about human reviewer performance.",
        "",
        "## Verdicts",
        "",
        "| ID | Hypothesis | Eligible-cell counts (worse / no clear / better) | "
        "Result |",
        "|---|---|---|---|",
    ]
    for key, text in payload["hypotheses"].items():
        decision = decisions[key]
        if "counts" in decision:
            c = decision["counts"]
            counts = f"{c['worse']} / {c['no clear difference']} / {c['better']}"
        else:
            counts = "; ".join(
                f"{model}: {c['worse']} / {c['no clear difference']} / {c['better']}"
                for model, c in decision["counts_by_model"].items()
            )
        result = "**Confirmed**" if decision["confirmed"] else "**Not confirmed**"
        lines.append(f"| {key} | {text} | {counts} | {result} |")
    lines.extend(
        [
            "",
            f"## All cells (error capture at {payload['primary_budget']:.0%})",
            "",
            "Differences are router capture minus confidence capture, with 95% "
            f"t-intervals across {payload['repeats']} repeats. Cells with fewer "
            f"than {payload['min_errors_per_repeat']} test errors per repeat are "
            "marked ineligible, as are cells with fewer than two repeats with errors.",
            "",
            "| Dataset | Model | Condition | Errors | Eligible | Confidence | "
            "Composite Δ (CI) | OOD gate Δ (CI) | Learned Δ (CI) |",
            "|---|---|---|---:|---|---:|---|---|---|",
        ]
    )
    for cell in payload["cells"]:
        parts = [
            f"{_fmt_capture(cell[name]['difference'], '+.3f')} {_fmt_interval(cell[name]['ci95'])}"
            for name in CHALLENGERS
        ]
        lines.append(
            f"| {cell['dataset']} | {cell['primary_model']} | {cell['condition']} | "
            f"{cell['mean_test_errors']:.0f} | {'yes' if cell['eligible'] else 'no'} | "
            f"{_fmt_capture(cell['confidence_capture'])} | " + " | ".join(parts) + " |"
        )
    lines.extend(
        [
            "",
            "## Descriptive summary by primary model (eligible cells)",
            "",
            "Counts of worse / no clear difference / better versus confidence. "
            "This breakdown is descriptive and was not a preregistered test "
            "except for the composite (H4).",
            "",
            "| Primary model | Composite | OOD gate | Learned router |",
            "|---|---|---|---|",
        ]
    )
    eligible = [c for c in payload["cells"] if c["eligible"]]
    for model in sorted({c["primary_model"] for c in eligible}):
        cells = [c for c in eligible if c["primary_model"] == model]
        parts = []
        for name in CHALLENGERS:
            counts = _counts(cells, name)
            parts.append(
                f"{counts['worse']} / {counts['no clear difference']} / "
                f"{counts['better']}"
            )
        lines.append(f"| {model} | " + " | ".join(parts) + " |")
    interpretation = payload.get("post_run_interpretation")
    if interpretation:
        lines.extend(
            ["", "## Interpretation (written after the run)", ""]
            + [f"{paragraph}\n" for paragraph in interpretation]
        )
    deviations = payload.get("deviations") or ["None."]
    lines.extend(
        ["", "## Deviations from the preregistration", ""]
        + [f"- {item}" for item in deviations]
        + [""]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    payload = run_confirmation_study(repeats=args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(build_report(payload), encoding="utf-8")
    print(f"Wrote confirmation study to {args.output} and {args.report}")


if __name__ == "__main__":
    main()
