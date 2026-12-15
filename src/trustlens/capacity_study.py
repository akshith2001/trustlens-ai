"""Preregistered test: does the value of extra reliability signals fall with capacity?

See ``docs/preregistration_capacity.md``. Datasets, the capacity ladder, seeds,
eligibility and decision rules are fixed here and in that document.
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

from trustlens.confirmation_study import _load_digits_compat, evaluate_cell
from trustlens.routing_experiment import (
    CONDITIONS,
    PRIMARY_BUDGET,
    RoutingDataset,
    _fmt_capture,
    _fmt_interval,
)

SCHEMA_VERSION = "1.0"
DEFAULT_OUTPUT = Path("results/capacity_study.json")
DEFAULT_REPORT = Path("reports/Capacity_Study_Report.md")
DEFAULT_FIGURE = Path("figures/capacity_gain.png")
SEED_OFFSET = 600
LADDER = (
    "forest_depth_1",
    "forest_depth_2",
    "forest_depth_4",
    "forest_depth_8",
    "forest_depth_full",
)
REFERENCE_MODEL = "logistic"
PERMUTATIONS = 10_000
HYPOTHESES = {
    "C1": "Gain falls as forest depth rises",
    "C2": "Gain is larger when the primary model fits worse",
    "C3": "At depth 1, the learned router beats confidence",
    "C4": "At unlimited depth, the learned router does not beat confidence",
}


def capacity_datasets() -> list[RoutingDataset]:
    clusters = make_classification(
        n_samples=4_000,
        n_features=12,
        n_informative=6,
        n_redundant=2,
        n_clusters_per_class=3,
        flip_y=0.03,
        class_sep=0.6,
        random_state=2031,
    )
    imbalanced = make_classification(
        n_samples=4_000,
        n_features=18,
        n_informative=7,
        n_redundant=4,
        weights=[0.75],
        flip_y=0.04,
        class_sep=0.7,
        random_state=2032,
    )
    digits = _load_digits_compat()
    return [
        RoutingDataset(
            "synthetic_capacity_clusters", *clusters, 0.5, "4,000 synthetic records"
        ),
        RoutingDataset(
            "synthetic_capacity_imbalanced",
            *imbalanced,
            0.5,
            "4,000 synthetic records, 25% positive class",
        ),
        RoutingDataset(
            "digits_odd_vs_even",
            digits.data,
            (digits.target % 2).astype(int),
            0.5,
            "1,797 real handwritten digits (replication dataset)",
        ),
    ]


def _gain(cell: dict[str, object]) -> float:
    return float(cell["learned_router"]["difference"])


def _above_zero(cell: dict[str, object]) -> bool:
    low = cell["learned_router"]["ci95"][0]
    return bool(not np.isnan(low) and low > 0)


def decide(cells: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    """Apply the preregistered decision rules."""

    eligible = [c for c in cells if c["eligible"]]
    ladder_rank = {model: rank for rank, model in enumerate(LADDER)}

    groups = []
    for dataset in sorted({c["dataset"] for c in eligible}):
        for condition in CONDITIONS:
            members = [
                c
                for c in eligible
                if c["dataset"] == dataset
                and c["condition"] == condition
                and c["primary_model"] in ladder_rank
            ]
            if len(members) >= 3:
                rho = spearmanr(
                    [ladder_rank[c["primary_model"]] for c in members],
                    [_gain(c) for c in members],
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
    c1 = bool(valid) and negative >= 0.8 * len(valid) and sign_p < 0.05

    fit = np.array([c["primary_balanced_accuracy"] for c in eligible], dtype=float)
    gain = np.array([_gain(c) for c in eligible], dtype=float)
    rho_fit = float(spearmanr(fit, gain).statistic) if len(eligible) > 2 else np.nan
    generator = np.random.default_rng(SEED_OFFSET)
    null = np.array(
        [
            spearmanr(fit, generator.permutation(gain)).statistic
            for _ in range(PERMUTATIONS)
        ]
    )
    perm_p = float((np.sum(null <= rho_fit) + 1) / (PERMUTATIONS + 1))
    c2 = bool(rho_fit < 0 and perm_p < 0.05)

    shallow = [c for c in eligible if c["primary_model"] == LADDER[0]]
    deep = [c for c in eligible if c["primary_model"] == LADDER[-1]]
    shallow_wins = sum(_above_zero(c) for c in shallow)
    deep_wins = sum(_above_zero(c) for c in deep)
    return {
        "C1": {
            "groups": groups,
            "negative_rho_groups": negative,
            "valid_groups": len(valid),
            "sign_test_p": round(sign_p, 6),
            "confirmed": c1,
        },
        "C2": {
            "spearman_rho": round(rho_fit, 6),
            "permutation_p": round(perm_p, 6),
            "eligible_cells": len(eligible),
            "confirmed": c2,
        },
        "C3": {
            "cells_above_zero": shallow_wins,
            "eligible_cells": len(shallow),
            "confirmed": bool(shallow) and shallow_wins > len(shallow) / 2,
        },
        "C4": {
            "cells_above_zero": deep_wins,
            "eligible_cells": len(deep),
            "confirmed": bool(deep) and deep_wins <= 1,
        },
    }


def run_capacity_study(
    *,
    repeats: int = 10,
    datasets: list[RoutingDataset] | None = None,
    models: tuple[str, ...] = (*LADDER, REFERENCE_MODEL),
) -> dict[str, object]:
    if repeats < 2:
        raise ValueError("repeats must be at least 2")
    selected = datasets if datasets is not None else capacity_datasets()
    cells = [
        evaluate_cell(dataset, condition, model, repeats, seed_offset=SEED_OFFSET)
        for dataset in selected
        for model in models
        for condition in CONDITIONS
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "preregistration": "docs/preregistration_capacity.md",
        "hypotheses": HYPOTHESES,
        "ladder": list(LADDER),
        "reference_model": REFERENCE_MODEL,
        "primary_budget": PRIMARY_BUDGET,
        "repeats": repeats,
        "seeds": [SEED_OFFSET + r for r in range(repeats)],
        "python_version": platform.python_version(),
        "dependency_versions": {
            package: version(package) for package in ("numpy", "scikit-learn", "scipy")
        },
        "cells": cells,
        "decisions": decide(cells),
        "deviations": [],
    }


def build_report(payload: dict[str, object]) -> str:
    d = payload["decisions"]
    rows = {
        "C1": f"ρ < 0 in {d['C1']['negative_rho_groups']} of "
        f"{d['C1']['valid_groups']} groups; sign-test p = {d['C1']['sign_test_p']:.4f}",
        "C2": f"ρ = {d['C2']['spearman_rho']:+.3f} over {d['C2']['eligible_cells']} "
        f"cells; permutation p = {d['C2']['permutation_p']:.4f}",
        "C3": f"above 0 in {d['C3']['cells_above_zero']} of "
        f"{d['C3']['eligible_cells']} depth-1 cells",
        "C4": f"above 0 in {d['C4']['cells_above_zero']} of "
        f"{d['C4']['eligible_cells']} unlimited-depth cells",
    }
    lines = [
        "# Capacity Study: Do Extra Reliability Signals Help Weaker Models More?",
        "",
        "Preregistered in "
        f"[`{payload['preregistration']}`](../{payload['preregistration']}) "
        "before this run. Retrospective routing evidence only.",
        "",
        "![Learned-router gain by forest depth](../figures/capacity_gain.png)",
        "",
        "## Verdicts",
        "",
        "| ID | Hypothesis | Evidence | Result |",
        "|---|---|---|---|",
    ]
    for key, text in payload["hypotheses"].items():
        result = "**Confirmed**" if d[key]["confirmed"] else "**Not confirmed**"
        lines.append(f"| {key} | {text} | {rows[key]} | {result} |")
    lines += [
        "",
        f"## All cells (error capture at {payload['primary_budget']:.0%})",
        "",
        "Gain is learned-router capture minus confidence capture, with a 95% "
        f"t-interval across {payload['repeats']} repeats.",
        "",
        "| Dataset | Condition | Model | Balanced accuracy | Errors | Eligible | "
        "Confidence | Learned gain (CI) | Composite Δ | OOD gate Δ |",
        "|---|---|---|---:|---:|---|---:|---|---:|---:|",
    ]
    for c in payload["cells"]:
        lines.append(
            f"| {c['dataset']} | {c['condition']} | {c['primary_model']} | "
            f"{c['primary_balanced_accuracy']:.3f} | {c['mean_test_errors']:.0f} | "
            f"{'yes' if c['eligible'] else 'no'} | {_fmt_capture(c['confidence_capture'])} | "
            f"{_fmt_capture(c['learned_router']['difference'], '+.3f')} "
            f"{_fmt_interval(c['learned_router']['ci95'])} | "
            f"{_fmt_capture(c['governance_composite']['difference'], '+.3f')} | "
            f"{_fmt_capture(c['ood_gate_then_confidence']['difference'], '+.3f')} |"
        )
    lines += [
        "",
        "## C1 groups",
        "",
        "| Dataset | Condition | Spearman ρ |",
        "|---|---|---:|",
    ]
    for g in d["C1"]["groups"]:
        lines.append(f"| {g['dataset']} | {g['condition']} | {g['rho']:+.3f} |")
    interpretation = payload.get("post_run_interpretation")
    if interpretation:
        lines += ["", "## Interpretation (written after the run)", ""]
        lines += [f"{p}\n" for p in interpretation]
    lines += ["", "## Deviations from the preregistration", ""]
    lines += [f"- {x}" for x in (payload.get("deviations") or ["None."])] + [""]
    return "\n".join(lines)


def write_figure(payload: dict[str, object], figure: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["1", "2", "4", "8", "∞"]
    colours = {
        "in_distribution": "#1f6feb",
        "covariate_shift": "#d9480f",
        "measurement_noise": "#2f9e44",
    }
    datasets = sorted({c["dataset"] for c in payload["cells"]})
    fig, axes = plt.subplots(1, len(datasets), figsize=(12, 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for axis, dataset in zip(axes, datasets, strict=True):
        for condition, colour in colours.items():
            values, lows, highs = [], [], []
            for model in payload["ladder"]:
                cell = next(
                    c
                    for c in payload["cells"]
                    if c["dataset"] == dataset
                    and c["condition"] == condition
                    and c["primary_model"] == model
                )
                values.append(cell["learned_router"]["difference"])
                lows.append(cell["learned_router"]["ci95"][0])
                highs.append(cell["learned_router"]["ci95"][1])
            x = np.arange(len(labels))
            axis.plot(
                x, values, marker="o", color=colour, label=condition.replace("_", " ")
            )
            axis.fill_between(x, lows, highs, color=colour, alpha=0.12)
        axis.axhline(0, color="#5b6475", linewidth=1)
        axis.set_xticks(np.arange(len(labels)), labels)
        axis.set_xlabel("Forest max depth")
        axis.set_title(dataset.replace("_", " "), fontsize=10)
        axis.grid(alpha=0.3)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Learned router − confidence\n(error capture at 20%)")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.suptitle("Learned-router gain over confidence by forest depth", fontsize=11)
    fig.tight_layout()
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()
    payload = run_capacity_study(repeats=args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if not args.no_figure:
        write_figure(payload, args.figure)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(build_report(payload), encoding="utf-8")
    print(f"Wrote capacity study to {args.output} and {args.report}")


if __name__ == "__main__":
    main()
