"""Preregistered generalisation of capacity-dependent routing.

See ``docs/preregistration_generalisation.md``. Offline hypotheses G1–G4 run
anywhere; the credit-domain hypothesis G5 needs network access (run with
``--credit``).
"""

from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr
from sklearn.datasets import make_classification

from trustlens.confirmation_study import _load_digits_compat, _verdict
from trustlens.routing_experiment import (
    CONDITIONS,
    PRIMARY_BUDGET,
    RoutingDataset,
    _capture_stat,
    _fmt_capture,
    _fmt_interval,
    _repeat_interval,
    error_capture,
    run_repeat,
)

SCHEMA_VERSION = "1.0"
DEFAULT_OUTPUT = Path("results/generalisation_study.json")
DEFAULT_REPORT = Path("reports/Generalisation_Study_Report.md")
DEFAULT_CREDIT_OUTPUT = Path("results/generalisation_credit.json")
DEFAULT_CREDIT_REPORT = Path("reports/Generalisation_Credit_Report.md")
SEED_OFFSET = 700
REPEATS = 8
CREDIT_REPEATS = 5
MIN_ERRORS_PER_REPEAT = 20
PERMUTATIONS = 10_000
LADDER = tuple(f"boosting_capacity_{rung}" for rung in range(1, 6))
REFERENCES = ("logistic", "forest_depth_full")
CREDIT_MODELS = ("forest_depth_1", "forest_depth_full", "logistic")
CREDIT_CONDITIONS = ("in_distribution", "covariate_shift")
ROUTERS = ("learned_router", "adaptive_router")
HYPOTHESES = {
    "G1": "Learned-router gain falls as boosting capacity rises",
    "G2": "Misfit gap predicts learned-router gain",
    "G3": "The adaptive router is clearly worse in at most 10% of eligible cells",
    "G4": "The adaptive router helps",
}
CREDIT_HYPOTHESIS = {
    "G5": "On real credit data, extra signals help the depth-1 forest more "
    "than the unlimited forest"
}


def generalisation_datasets() -> list[RoutingDataset]:
    a = make_classification(
        n_samples=4_000,
        n_features=14,
        n_informative=6,
        n_redundant=3,
        n_clusters_per_class=3,
        flip_y=0.03,
        class_sep=0.6,
        random_state=2041,
    )
    b = make_classification(
        n_samples=4_000,
        n_features=20,
        n_informative=8,
        n_redundant=4,
        weights=[0.7],
        flip_y=0.04,
        class_sep=0.7,
        random_state=2042,
    )
    digits = _load_digits_compat()
    return [
        RoutingDataset("synthetic_general_a", *a, 0.5, "4,000 synthetic records"),
        RoutingDataset(
            "synthetic_general_b", *b, 0.5, "4,000 synthetic records, 30% positive"
        ),
        RoutingDataset(
            "digits_low_vs_high",
            digits.data,
            (digits.target >= 5).astype(int),
            0.5,
            "1,797 real handwritten digits; digit 5 or above",
        ),
    ]


def heloc_routing_dataset() -> RoutingDataset:
    """FICO HELOC with median imputation, as preregistered (needs network)."""

    from trustlens.external_validation import load_heloc_reference

    features, target = load_heloc_reference()
    filled = features.fillna(features.median()).to_numpy(dtype=float)
    return RoutingDataset(
        "fico_heloc", filled, target, 0.5, "9,871 FICO HELOC credit records"
    )


def evaluate_cell(
    dataset: RoutingDataset, condition: str, model: str, repeats: int
) -> dict[str, object]:
    outcomes = [
        run_repeat(dataset, condition, SEED_OFFSET + r, primary_model=model)
        for r in range(repeats)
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
        "misfit_gap": round(float(np.mean([o.primary_misfit for o in outcomes])), 6),
        "adaptive_chose_learned": int(
            sum(o.adaptive_choice == "learned_router" for o in outcomes)
        ),
        "confidence_capture": _capture_stat(
            [capture(o, "confidence_only") for o in outcomes]
        ),
    }
    for name in ROUTERS:
        differences = [
            capture(o, name) - capture(o, "confidence_only") for o in outcomes
        ]
        interval = _repeat_interval(differences)
        cell[name] = {
            "gain": _capture_stat(differences),
            "ci95": interval,
            "verdict": _verdict(interval),
        }
    return cell


def decide(cells: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    eligible = [c for c in cells if c["eligible"]]
    rank = {model: index for index, model in enumerate(LADDER)}

    groups = []
    for dataset in sorted({c["dataset"] for c in eligible}):
        for condition in CONDITIONS:
            members = [
                c
                for c in eligible
                if c["dataset"] == dataset
                and c["condition"] == condition
                and c["primary_model"] in rank
            ]
            if len(members) >= 3:
                rho = spearmanr(
                    [rank[c["primary_model"]] for c in members],
                    [c["learned_router"]["gain"] for c in members],
                ).statistic
                groups.append(
                    {"dataset": dataset, "condition": condition, "rho": float(rho)}
                )
    valid = [g for g in groups if not np.isnan(g["rho"])]
    negative = sum(g["rho"] < 0 for g in valid)
    sign_p = (
        float(binomtest(negative, len(valid), 0.5, alternative="greater").pvalue)
        if valid
        else float("nan")
    )

    misfit = np.array([c["misfit_gap"] for c in eligible], dtype=float)
    gain = np.array([c["learned_router"]["gain"] for c in eligible], dtype=float)
    rho = float(spearmanr(misfit, gain).statistic) if len(eligible) > 2 else np.nan
    generator = np.random.default_rng(SEED_OFFSET)
    null = np.array(
        [
            spearmanr(misfit, generator.permutation(gain)).statistic
            for _ in range(PERMUTATIONS)
        ]
    )
    perm_p = float((np.sum(null >= rho) + 1) / (PERMUTATIONS + 1))
    within = {}
    for dataset in sorted({c["dataset"] for c in eligible}):
        group = [c for c in eligible if c["dataset"] == dataset]
        if len(group) > 2:
            within[dataset] = round(
                float(
                    spearmanr(
                        [c["misfit_gap"] for c in group],
                        [c["learned_router"]["gain"] for c in group],
                    ).statistic
                ),
                6,
            )
    adaptive = [c["adaptive_router"]["verdict"] for c in eligible]
    total = len(eligible)
    return {
        "G1": {
            "groups": groups,
            "negative_rho_groups": negative,
            "valid_groups": len(valid),
            "sign_test_p": round(sign_p, 6),
            "confirmed": bool(valid) and negative >= 0.8 * len(valid) and sign_p < 0.05,
        },
        "G2": {
            "spearman_rho": round(rho, 6),
            "permutation_p": round(perm_p, 6),
            "within_dataset_rho": within,
            "confirmed": bool(
                rho > 0
                and perm_p < 0.05
                and sum(value > 0 for value in within.values()) >= 2
            ),
        },
        "G3": {
            "worse_cells": adaptive.count("worse"),
            "eligible_cells": total,
            "confirmed": total > 0 and adaptive.count("worse") <= 0.10 * total,
        },
        "G4": {
            "better_cells": adaptive.count("better"),
            "eligible_cells": total,
            "confirmed": total > 0 and adaptive.count("better") >= 0.25 * total,
        },
    }


def decide_credit(cells: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    by_key = {(c["condition"], c["primary_model"]): c for c in cells}
    comparisons = {}
    for condition in CREDIT_CONDITIONS:
        shallow = by_key[(condition, "forest_depth_1")]["learned_router"]["gain"]
        deep = by_key[(condition, "forest_depth_full")]["learned_router"]["gain"]
        comparisons[condition] = {
            "depth_1_gain": shallow,
            "unlimited_gain": deep,
            "shallow_exceeds_deep": shallow is not None
            and deep is not None
            and shallow > deep,
        }
    adaptive_verdicts = [c["adaptive_router"]["verdict"] for c in cells]
    adaptive_worse = adaptive_verdicts.count("worse")
    return {
        "G5": {
            "comparisons": comparisons,
            "adaptive_worse_cells": adaptive_worse,
            "confirmed": all(v["shallow_exceeds_deep"] for v in comparisons.values())
            and adaptive_worse == 0
            and "unavailable" not in adaptive_verdicts,
        }
    }


def _metadata() -> dict[str, object]:
    return {
        "schema_version": SCHEMA_VERSION,
        "preregistration": "docs/preregistration_generalisation.md",
        "primary_budget": PRIMARY_BUDGET,
        "python_version": platform.python_version(),
        "dependency_versions": {
            package: version(package) for package in ("numpy", "scikit-learn", "scipy")
        },
        "deviations": [],
    }


def run_generalisation_study(
    *,
    repeats: int = REPEATS,
    datasets: list[RoutingDataset] | None = None,
    models: tuple[str, ...] = (*LADDER, *REFERENCES),
) -> dict[str, object]:
    if repeats < 2:
        raise ValueError("repeats must be at least 2")
    selected = datasets if datasets is not None else generalisation_datasets()
    cells = [
        evaluate_cell(dataset, condition, model, repeats)
        for dataset in selected
        for model in models
        for condition in CONDITIONS
    ]
    return {
        **_metadata(),
        "hypotheses": HYPOTHESES,
        "ladder": list(LADDER),
        "repeats": repeats,
        "cells": cells,
        "decisions": decide(cells),
    }


def run_credit_study(
    *, repeats: int = CREDIT_REPEATS, dataset: RoutingDataset | None = None
) -> dict[str, object]:
    data = dataset if dataset is not None else heloc_routing_dataset()
    cells = [
        evaluate_cell(data, condition, model, repeats)
        for model in CREDIT_MODELS
        for condition in CREDIT_CONDITIONS
    ]
    return {
        **_metadata(),
        "hypotheses": CREDIT_HYPOTHESIS,
        "repeats": repeats,
        "cells": cells,
        "decisions": decide_credit(cells),
    }


def _cell_table(cells: list[dict[str, object]]) -> list[str]:
    lines = [
        "| Dataset | Condition | Model | Misfit gap | Errors | Eligible | "
        "Confidence | Learned gain (CI) | Adaptive gain (CI) | Adaptive chose learned |",
        "|---|---|---|---:|---:|---|---:|---|---|---:|",
    ]
    for c in cells:
        lines.append(
            f"| {c['dataset']} | {c['condition']} | {c['primary_model']} | "
            f"{c['misfit_gap']:+.4f} | {c['mean_test_errors']:.0f} | "
            f"{'yes' if c['eligible'] else 'no'} | {_fmt_capture(c['confidence_capture'])} | "
            f"{_fmt_capture(c['learned_router']['gain'], '+.3f')} {_fmt_interval(c['learned_router']['ci95'])} | "
            f"{_fmt_capture(c['adaptive_router']['gain'], '+.3f')} {_fmt_interval(c['adaptive_router']['ci95'])} | "
            f"{c['adaptive_chose_learned']} |"
        )
    return lines


def _evidence(key: str, decision: dict[str, object]) -> str:
    if key == "G1":
        return (
            f"ρ < 0 in {decision['negative_rho_groups']} of {decision['valid_groups']} "
            f"groups; sign-test p = {decision['sign_test_p']:.4f}"
        )
    if key == "G2":
        within = ", ".join(
            f"{k} {v:+.2f}" for k, v in decision["within_dataset_rho"].items()
        )
        return (
            f"pooled ρ = {decision['spearman_rho']:+.3f}, permutation p = "
            f"{decision['permutation_p']:.4f}; within datasets: {within}"
        )
    if key == "G3":
        return f"clearly worse in {decision['worse_cells']} of {decision['eligible_cells']} cells"
    if key == "G4":
        return f"clearly better in {decision['better_cells']} of {decision['eligible_cells']} cells"
    parts = "; ".join(
        f"{condition}: depth 1 {_fmt_capture(v['depth_1_gain'], '+.3f')} vs unlimited {_fmt_capture(v['unlimited_gain'], '+.3f')}"
        for condition, v in decision["comparisons"].items()
    )
    return (
        f"{parts}; adaptive clearly worse in {decision['adaptive_worse_cells']} cells"
    )


def build_report(payload: dict[str, object], title: str) -> str:
    lines = [
        f"# {title}",
        "",
        "Preregistered in "
        f"[`{payload['preregistration']}`](../{payload['preregistration']}) "
        "before this run. Retrospective routing evidence only.",
        "",
        "## Verdicts",
        "",
        "| ID | Hypothesis | Evidence | Result |",
        "|---|---|---|---|",
    ]
    for key, text in payload["hypotheses"].items():
        decision = payload["decisions"][key]
        result = "**Confirmed**" if decision["confirmed"] else "**Not confirmed**"
        lines.append(f"| {key} | {text} | {_evidence(key, decision)} | {result} |")
    lines += [
        "",
        f"## All cells (error capture at {payload['primary_budget']:.0%})",
        "",
        "Gains are router capture minus confidence capture, with 95% t-intervals "
        f"across {payload['repeats']} repeats. 'Adaptive chose learned' counts the "
        "repeats in which the calibration-only policy picked the learned router.",
        "",
        *_cell_table(payload["cells"]),
    ]
    interpretation = payload.get("post_run_interpretation")
    if interpretation:
        lines += ["", "## Interpretation (written after the run)", ""]
        lines += [f"{p}\n" for p in interpretation]
    lines += ["", "## Deviations from the preregistration", ""]
    lines += [f"- {x}" for x in (payload.get("deviations") or ["None."])] + [""]
    return "\n".join(lines)


def _write(payload: dict[str, object], output: Path, report: Path, title: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(build_report(payload, title), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument(
        "--credit", action="store_true", help="Run only G5 (needs network)"
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    if args.credit:
        payload = run_credit_study(repeats=args.repeats or CREDIT_REPEATS)
        output = args.output or DEFAULT_CREDIT_OUTPUT
        report = args.report or DEFAULT_CREDIT_REPORT
        title = "Generalisation Study: Credit-Domain Routing (G5)"
    else:
        payload = run_generalisation_study(repeats=args.repeats or REPEATS)
        output = args.output or DEFAULT_OUTPUT
        report = args.report or DEFAULT_REPORT
        title = "Generalisation Study: Capacity-Dependent Routing (G1–G4)"
    _write(payload, output, report, title)
    print(f"Wrote {output} and {report}")


if __name__ == "__main__":
    main()
