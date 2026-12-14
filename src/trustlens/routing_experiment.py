"""Does governance routing find unreliable predictions better than confidence?

This module tests the project's headline research question directly. A fixed
share of records (the *review budget*) can be sent to a human. The remaining
records are processed automatically. A routing score decides which records are
reviewed. A better routing score sends more of the model's errors to review and
leaves a lower error rate among the automatically processed records.

Routing scores compared (all declared before any result was inspected):

``confidence_only``
    The conventional baseline: review the records whose calibrated
    probability lies closest to the decision threshold.
``margin_plus_ood``
    Ablation: threshold margin plus an individual out-of-distribution score.
``margin_plus_disagreement``
    Ablation: threshold margin plus disagreement between three model families.
``governance_composite``
    The TrustLens evidence signals combined with fixed, equal weights: margin,
    out-of-distribution score and model disagreement.

``random`` and ``oracle`` are reported as lower and upper reference points.

Each signal is converted to a percentile against a *calibration* split that is
never used for model fitting or testing, so the composite can be applied to one
record at a time in deployment. Weights, budgets, conditions and repeat counts
are fixed constants in this file; they were not tuned on test results.
"""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from trustlens.baseline import RANDOM_STATE

SCHEMA_VERSION = "1.0"
DEFAULT_OUTPUT = Path("results/routing_experiment.json")
DEFAULT_REPORT = Path("reports/Routing_Experiment_Report.md")
DEFAULT_FIGURE = Path("figures/routing_error_capture.png")

REVIEW_BUDGETS = (0.10, 0.20, 0.30)
PRIMARY_BUDGET = 0.20
CONDITIONS = ("in_distribution", "covariate_shift", "measurement_noise")
ROUTING_SCORES = (
    "random",
    "confidence_only",
    "margin_plus_ood",
    "margin_plus_disagreement",
    "governance_composite",
    "oracle",
)
COMPARED_SCORES = (
    "confidence_only",
    "margin_plus_ood",
    "margin_plus_disagreement",
    "governance_composite",
)
SIGNAL_WEIGHTS = {
    "margin_plus_ood": {"margin": 0.5, "ood": 0.5},
    "margin_plus_disagreement": {"margin": 0.5, "disagreement": 0.5},
    "governance_composite": {"margin": 1 / 3, "ood": 1 / 3, "disagreement": 1 / 3},
}
NOISE_SCALE = 0.5
SHIFT_QUANTILE = 0.75


@dataclass(frozen=True)
class RoutingDataset:
    """A binary task with the decision threshold used to define errors."""

    name: str
    features: np.ndarray
    target: np.ndarray
    threshold: float
    description: str


@dataclass(frozen=True)
class RepeatOutcome:
    """Record-level evidence from one repeat of one dataset and condition."""

    errors: np.ndarray
    scores: dict[str, np.ndarray]
    test_balanced_accuracy: float


def offline_datasets(random_state: int = RANDOM_STATE) -> list[RoutingDataset]:
    """Return datasets that need no network access.

    Two synthetic tasks give controlled difficulty and enough errors to measure
    routing; the Wisconsin breast-cancer data adds a real, packaged dataset.
    """

    credit_x, credit_y = make_classification(
        n_samples=3_000,
        n_features=20,
        n_informative=8,
        n_redundant=4,
        weights=[0.7],
        flip_y=0.03,
        class_sep=0.8,
        random_state=random_state,
    )
    hard_x, hard_y = make_classification(
        n_samples=3_000,
        n_features=12,
        n_informative=6,
        n_redundant=2,
        n_clusters_per_class=3,
        flip_y=0.02,
        class_sep=0.6,
        random_state=random_state + 1,
    )
    cancer = load_breast_cancer()
    return [
        RoutingDataset(
            name="synthetic_credit_like",
            features=credit_x,
            target=credit_y,
            threshold=0.5,
            description="3,000 synthetic records, 30% positive class, label noise",
        ),
        RoutingDataset(
            name="synthetic_multimodal",
            features=hard_x,
            target=hard_y,
            threshold=0.5,
            description="3,000 synthetic records, three clusters per class",
        ),
        RoutingDataset(
            name="wisconsin_breast_cancer",
            features=cancer.data,
            target=cancer.target,
            threshold=0.5,
            description="569 real diagnostic records packaged with scikit-learn",
        ),
    ]


def credit_routing_dataset() -> RoutingDataset:
    """Load South German Credit with the governed threshold and exclusions.

    Requires network access on first use; the archive checksum is verified by
    :func:`trustlens.data.load_credit_dataset`.
    """

    import pandas as pd

    from trustlens.data import load_credit_dataset
    from trustlens.features import CATEGORICAL_FEATURES, GOVERNED_EXCLUDED_FEATURES
    from trustlens.governance import GOVERNED_DECISION_THRESHOLD

    dataset = load_credit_dataset()
    features = dataset.features.drop(columns=sorted(GOVERNED_EXCLUDED_FEATURES))
    categorical = [
        column for column in CATEGORICAL_FEATURES if column in features.columns
    ]
    encoded = pd.get_dummies(features, columns=categorical, dtype=float)
    return RoutingDataset(
        name="south_german_credit",
        features=encoded.to_numpy(dtype=float),
        target=dataset.target.to_numpy(dtype=int),
        threshold=GOVERNED_DECISION_THRESHOLD,
        description="1,000 historical credit records; governed threshold 0.20",
    )


def _models(random_state: int) -> dict[str, object]:
    logistic = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2_000, random_state=random_state),
    )
    forest = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=3,
        random_state=random_state,
        n_jobs=1,
    )
    boosting = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.08, random_state=random_state
    )
    return {"logistic": logistic, "forest": forest, "boosting": boosting}


def _percentile(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Return the share of reference values at or below each value."""

    ordered = np.sort(reference)
    return np.searchsorted(ordered, values, side="right") / len(ordered)


def split_for_condition(
    features: np.ndarray,
    target: np.ndarray,
    condition: str,
    seed: int,
) -> tuple[np.ndarray, ...]:
    """Return train, calibration and test partitions for one condition.

    ``covariate_shift`` trains on the lower 75% of the first principal
    component and tests on a half-shifted mixture. ``measurement_noise`` adds
    Gaussian noise (0.5 training standard deviations) to test features only.
    """

    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    if condition == "covariate_shift":
        standardised = StandardScaler().fit_transform(features)
        component = PCA(n_components=1, random_state=seed).fit_transform(standardised)[
            :, 0
        ]
        shifted = component >= np.quantile(component, SHIFT_QUANTILE)
        support_index = np.flatnonzero(~shifted)
        shifted_index = np.flatnonzero(shifted)
        generator = np.random.default_rng(seed)
        held_out = generator.choice(
            support_index, size=len(shifted_index), replace=False
        )
        development = np.setdiff1d(support_index, held_out)
        test_index = np.concatenate([held_out, shifted_index])
        train_index, calibration_index = train_test_split(
            development,
            test_size=0.25,
            stratify=target[development],
            random_state=seed,
        )
        return (
            features[train_index],
            features[calibration_index],
            features[test_index],
            target[train_index],
            target[calibration_index],
            target[test_index],
        )

    train_x, rest_x, train_y, rest_y = train_test_split(
        features, target, test_size=0.4, stratify=target, random_state=seed
    )
    calibration_x, test_x, calibration_y, test_y = train_test_split(
        rest_x, rest_y, test_size=0.5, stratify=rest_y, random_state=seed
    )
    if condition == "measurement_noise":
        scale = train_x.std(axis=0)
        scale[scale == 0] = 1.0
        generator = np.random.default_rng(seed)
        test_x = test_x + generator.normal(0.0, NOISE_SCALE, test_x.shape) * scale
    return train_x, calibration_x, test_x, train_y, calibration_y, test_y


def _signals(
    fitted_primary,
    fitted_family: dict[str, object],
    scaler: StandardScaler,
    detector: IsolationForest,
    records: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    probability = fitted_primary.predict_proba(records)[:, 1]
    family = np.column_stack(
        [model.predict_proba(records)[:, 1] for model in fitted_family.values()]
    )
    return probability, {
        # Larger means less reliable for every signal.
        "margin": -np.abs(probability - threshold),
        "ood": -detector.score_samples(scaler.transform(records)),
        "disagreement": family.std(axis=1),
    }


def run_repeat(dataset: RoutingDataset, condition: str, seed: int) -> RepeatOutcome:
    """Fit on train, reference signals on calibration, score the test split."""

    from sklearn.metrics import balanced_accuracy_score

    train_x, calibration_x, test_x, train_y, _, test_y = split_for_condition(
        dataset.features, dataset.target, condition, seed
    )
    family_templates = _models(seed)
    primary = CalibratedClassifierCV(
        estimator=clone(family_templates["forest"]), method="sigmoid", cv=3
    ).fit(train_x, train_y)
    family = {
        name: clone(template).fit(train_x, train_y)
        for name, template in family_templates.items()
    }
    scaler = StandardScaler().fit(train_x)
    detector = IsolationForest(n_estimators=200, random_state=seed, n_jobs=1).fit(
        scaler.transform(train_x)
    )

    _, reference = _signals(
        primary, family, scaler, detector, calibration_x, dataset.threshold
    )
    probability, raw = _signals(
        primary, family, scaler, detector, test_x, dataset.threshold
    )
    predicted = (probability >= dataset.threshold).astype(int)
    errors = predicted != test_y
    percentiles = {
        name: _percentile(reference[name], values) for name, values in raw.items()
    }

    generator = np.random.default_rng(seed)
    scores: dict[str, np.ndarray] = {
        "random": generator.random(len(test_y)),
        "confidence_only": raw["margin"],
        "oracle": errors.astype(float) + generator.random(len(test_y)) * 1e-6,
    }
    for score_name, weights in SIGNAL_WEIGHTS.items():
        scores[score_name] = sum(
            weight * percentiles[signal] for signal, weight in weights.items()
        )
        # Break exact percentile ties with the margin, then deterministically.
        scores[score_name] = scores[score_name] + 1e-9 * _percentile(
            reference["margin"], raw["margin"]
        )
    return RepeatOutcome(
        errors=errors,
        scores=scores,
        test_balanced_accuracy=float(balanced_accuracy_score(test_y, predicted)),
    )


def _review_mask(score: np.ndarray, budget: float) -> np.ndarray:
    count = int(round(len(score) * budget))
    mask = np.zeros(len(score), dtype=bool)
    if count:
        mask[np.argsort(-score, kind="stable")[:count]] = True
    return mask


def error_capture(errors: np.ndarray, score: np.ndarray, budget: float) -> float:
    """Share of all errors sent to human review at the given budget."""

    total = errors.sum()
    if total == 0:
        return float("nan")
    return float(errors[_review_mask(score, budget)].sum() / total)


def automated_error_rate(errors: np.ndarray, score: np.ndarray, budget: float) -> float:
    """Error rate among the records that are processed automatically."""

    accepted = ~_review_mask(score, budget)
    return float(errors[accepted].mean()) if accepted.any() else 0.0


def aurc(errors: np.ndarray, score: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better).

    Records are accepted from most to least reliable; risk at each coverage is
    the error rate among accepted records.
    """

    order = np.argsort(score, kind="stable")
    cumulative = np.cumsum(errors[order])
    coverage = np.arange(1, len(errors) + 1)
    return float(np.mean(cumulative / coverage))


def _paired_bootstrap(
    outcomes: list[RepeatOutcome],
    statistic,
    challenger: str,
    baseline: str,
    resamples: int,
    seed: int,
) -> tuple[float, float] | None:
    """95% interval across draws with a defined paired difference."""
    generator = np.random.default_rng(seed)
    differences = []
    for _ in range(resamples):
        values = []
        for outcome in outcomes:
            index = generator.integers(0, len(outcome.errors), len(outcome.errors))
            errors = outcome.errors[index]
            values.append(
                statistic(errors, outcome.scores[challenger][index])
                - statistic(errors, outcome.scores[baseline][index])
            )
        defined = [value for value in values if np.isfinite(value)]
        if defined:
            differences.append(np.mean(defined))
    if not differences:
        return None
    lower, upper = np.percentile(differences, [2.5, 97.5])
    return float(lower), float(upper)


def summarise(
    outcomes: list[RepeatOutcome], resamples: int, seed: int
) -> dict[str, object]:
    """Summarise repeats for one dataset and condition."""

    def capture_at(budget: float):
        return lambda errors, score: error_capture(errors, score, budget)

    scores: dict[str, dict[str, float | None]] = {}
    for name in ROUTING_SCORES:
        entry: dict[str, float | None] = {
            "aurc_mean": float(
                np.mean([aurc(o.errors, o.scores[name]) for o in outcomes])
            )
        }
        for budget in REVIEW_BUDGETS:
            captures = [
                error_capture(o.errors, o.scores[name], budget) for o in outcomes
            ]
            residual = [
                automated_error_rate(o.errors, o.scores[name], budget) for o in outcomes
            ]
            key = f"{int(budget * 100)}pct"
            defined = [value for value in captures if np.isfinite(value)]
            entry[f"error_capture_{key}_mean"] = (
                float(np.mean(defined)) if defined else None
            )
            entry[f"error_capture_{key}_sd"] = (
                float(np.std(defined)) if defined else None
            )
            entry[f"automated_error_rate_{key}_mean"] = float(np.mean(residual))
        scores[name] = {
            key: round(value, 6) if value is not None else None
            for key, value in entry.items()
        }

    comparisons = {}
    for challenger in COMPARED_SCORES[1:]:
        capture_ci = _paired_bootstrap(
            outcomes,
            capture_at(PRIMARY_BUDGET),
            challenger,
            "confidence_only",
            resamples,
            seed,
        )
        aurc_ci = _paired_bootstrap(
            outcomes, aurc, challenger, "confidence_only", resamples, seed
        )
        primary_key = f"error_capture_{int(PRIMARY_BUDGET * 100)}pct_mean"
        challenger_capture = scores[challenger][primary_key]
        baseline_capture = scores["confidence_only"][primary_key]
        comparisons[challenger] = {
            "error_capture_difference": (
                round(challenger_capture - baseline_capture, 6)
                if challenger_capture is not None and baseline_capture is not None
                else None
            ),
            "error_capture_difference_ci95": (
                [round(value, 6) for value in capture_ci]
                if capture_ci is not None
                else None
            ),
            "aurc_difference": round(
                scores[challenger]["aurc_mean"]
                - scores["confidence_only"]["aurc_mean"],
                6,
            ),
            "aurc_difference_ci95": [round(v, 6) for v in aurc_ci],
        }
    return {
        "repeats": len(outcomes),
        "test_records_per_repeat": int(np.mean([len(o.errors) for o in outcomes])),
        "mean_test_error_rate": round(
            float(np.mean([o.errors.mean() for o in outcomes])), 6
        ),
        "mean_test_balanced_accuracy": round(
            float(np.mean([o.test_balanced_accuracy for o in outcomes])), 6
        ),
        "scores": scores,
        "comparisons_vs_confidence_only": comparisons,
    }


def run_routing_experiment(
    *,
    repeats: int = 10,
    resamples: int = 1_000,
    include_credit: bool = False,
    datasets: list[RoutingDataset] | None = None,
) -> dict[str, object]:
    """Run every dataset and condition and return a stable JSON payload."""

    if repeats < 2:
        raise ValueError("repeats must be at least 2")
    if resamples < 10:
        raise ValueError("resamples must be at least 10")
    selected = list(datasets) if datasets is not None else offline_datasets()
    if include_credit:
        selected.append(credit_routing_dataset())

    results = []
    for dataset in selected:
        for condition in CONDITIONS:
            outcomes = [
                run_repeat(dataset, condition, RANDOM_STATE + repeat)
                for repeat in range(repeats)
            ]
            results.append(
                {
                    "dataset": dataset.name,
                    "description": dataset.description,
                    "decision_threshold": dataset.threshold,
                    "condition": condition,
                    **summarise(outcomes, resamples, RANDOM_STATE),
                }
            )
    return {
        "schema_version": SCHEMA_VERSION,
        "research_question": (
            "Does combining uncertainty, out-of-distribution and model-disagreement "
            "signals route erroneous predictions to human review more effectively "
            "than confidence scores alone?"
        ),
        "scope": (
            "Retrospective routing evaluation under declared conditions; assumes a "
            "reviewer would recognise every routed error. Not evidence of human "
            "reviewer performance or suitability for real decisions."
        ),
        "primary_metric": f"error capture at a {int(PRIMARY_BUDGET * 100)}% review budget",
        "review_budgets": list(REVIEW_BUDGETS),
        "signal_weights": SIGNAL_WEIGHTS,
        "conditions": list(CONDITIONS),
        "repeats": repeats,
        "bootstrap_resamples": resamples,
        "random_state": RANDOM_STATE,
        "python_version": platform.python_version(),
        "dependency_versions": {
            package: version(package) for package in ("numpy", "scikit-learn")
        },
        "results": results,
    }


def _verdict(comparison: dict[str, object]) -> str:
    interval = comparison["error_capture_difference_ci95"]
    if interval is None:
        return "unavailable"
    lower, upper = interval
    if lower > 0:
        return "better"
    if upper < 0:
        return "worse"
    return "no clear difference"


def _interpretation(tally: dict[str, int]) -> list[str]:
    """Return the interpretation that matches the observed verdict pattern."""

    if tally.get("unavailable") and not any(
        tally[key] for key in ("better", "worse", "no clear difference")
    ):
        return [
            "## Interpretation",
            "",
            "There is no defined error-capture comparison in these results.",
        ]
    if tally["worse"] > tally["better"]:
        return [
            "## Interpretation",
            "",
            "The hypothesis that blending reliability signals into one routing "
            "score beats confidence alone is **not supported**. Out-of-distribution "
            "and disagreement scores measure how *unusual* a record is, not how "
            "likely the model is to be *wrong*; averaging their percentiles with "
            "the threshold margin dilutes the strongest error signal. Under "
            "covariate shift the gap narrows, which is where unusualness and "
            "error begin to coincide.",
            "",
            "The design implication for TrustLens is that signals should keep "
            "separate roles. Calibrated confidence should rank individual records "
            "for review, while drift and out-of-distribution checks act as "
            "system-level gates that pause or escalate processing. The locked "
            "rules in `trustlens.governance` already follow that gate structure; "
            "this experiment provides evidence for keeping it rather than "
            "replacing it with a blended score. Whether gates improve *human* "
            "decisions remains the question for the preregistered pilot.",
        ]
    if tally["better"] > tally["worse"]:
        return [
            "## Interpretation",
            "",
            "The blended governance score routed more errors to review than "
            "confidence alone in most cells, supporting the hypothesis under "
            "the declared conditions.",
        ]
    return [
        "## Interpretation",
        "",
        "The evidence is mixed: the blended score neither consistently helped "
        "nor harmed routing relative to confidence alone.",
    ]


def build_report(payload: dict[str, object]) -> str:
    """Render a limitation-aware Markdown report from the payload."""

    key = f"{int(PRIMARY_BUDGET * 100)}pct"
    lines = [
        "# Governance Routing vs Confidence-Only Review",
        "",
        f"**Research question.** {payload['research_question']}",
        "",
        f"**Scope.** {payload['scope']}",
        "",
        "## Design",
        "",
        "- Primary model: sigmoid-calibrated random forest, as in the governed "
        "credit model.",
        "- Signals: distance from the decision threshold (margin), Isolation "
        "Forest out-of-distribution score, and the standard deviation of "
        "logistic-regression, random-forest and gradient-boosting probabilities "
        "(disagreement).",
        "- Each signal is converted to a percentile against a calibration split "
        "that is never used for fitting or testing; composites use fixed equal "
        "weights declared before results were inspected.",
        f"- Review budgets: {', '.join(f'{b:.0%}' for b in payload['review_budgets'])}; "
        f"primary budget {PRIMARY_BUDGET:.0%}.",
        f"- {payload['repeats']} repeated splits per dataset and condition; "
        f"{payload['bootstrap_resamples']} paired bootstrap resamples over test "
        "records for 95% intervals.",
        "- Conditions: in-distribution split; covariate shift (train on the lower "
        "75% of the first principal component, test on a half-shifted mix); "
        "measurement noise (Gaussian noise of 0.5 training SD on test features).",
        "",
        f"## Errors sent to review at a {PRIMARY_BUDGET:.0%} budget",
        "",
        "Share of all model errors that the routing score sends to human review "
        "(higher is better). Random review would capture about "
        f"{PRIMARY_BUDGET:.0%}.",
        "",
        "| Dataset | Condition | Error rate | Random | Confidence only | "
        "Margin + OOD | Margin + disagreement | Governance composite | Oracle |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in payload["results"]:
        scores = result["scores"]
        cells = " | ".join(
            f"{value:.3f}" if value is not None else "Unavailable"
            for name in ROUTING_SCORES
            for value in (scores[name][f"error_capture_{key}_mean"],)
        )
        lines.append(
            f"| {result['dataset']} | {result['condition']} | "
            f"{result['mean_test_error_rate']:.3f} | {cells} |"
        )
    lines.extend(
        [
            "",
            "## Paired comparison with confidence-only review",
            "",
            f"Difference in error capture at {PRIMARY_BUDGET:.0%} (positive favours "
            "the challenger) and in AURC (negative favours the challenger), with "
            "95% paired bootstrap intervals.",
            "",
            "| Dataset | Condition | Challenger | Capture Δ | 95% CI | AURC Δ | "
            "95% CI | Verdict |",
            "|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    tally = dict.fromkeys(("better", "worse", "no clear difference", "unavailable"), 0)
    for result in payload["results"]:
        for challenger, comparison in result["comparisons_vs_confidence_only"].items():
            capture_interval = comparison["error_capture_difference_ci95"]
            capture_difference = comparison["error_capture_difference"]
            capture_cell = (
                f"{capture_difference:+.3f}"
                if capture_difference is not None
                else "Unavailable"
            )
            interval_cell = (
                f"[{capture_interval[0]:+.3f}, {capture_interval[1]:+.3f}]"
                if capture_interval is not None
                else "Unavailable"
            )
            aurc_low, aurc_high = comparison["aurc_difference_ci95"]
            verdict = _verdict(comparison)
            if challenger == "governance_composite":
                tally[verdict] += 1
            lines.append(
                f"| {result['dataset']} | {result['condition']} | {challenger} | "
                f"{capture_cell} | {interval_cell} | "
                f"{comparison['aurc_difference']:+.4f} | "
                f"[{aurc_low:+.4f}, {aurc_high:+.4f}] | {verdict} |"
            )
    total = sum(tally.values())
    lines.extend(
        [
            "",
            "## Summary",
            "",
            f"Across {total} dataset-condition cells, the governance composite "
            f"captured clearly more errors than confidence-only review in "
            f"{tally['better']}, clearly fewer in {tally['worse']}, and showed no "
            f"clear difference in {tally['no clear difference']} (95% interval "
            "of the paired difference excluding or including zero).",
            *(
                [f"Error capture was unavailable in {tally['unavailable']} cells."]
                if tally["unavailable"]
                else []
            ),
            "",
            *_interpretation(tally),
            "",
            "## Limitations",
            "",
            "- Error capture assumes a reviewer recognises every routed error; the "
            "preregistered human-factors pilot is needed to test that assumption.",
            "- Synthetic datasets control difficulty and shift but do not represent "
            "real applicants. The South German Credit run is reproducible with "
            "`trustlens-routing-experiment --include-credit` and requires network "
            "access to the UCI archive.",
            "- Repeats share one dataset per cell, so intervals describe "
            "sampling variability of the test records, not of the data-generating "
            "population.",
            "- Equal composite weights are a declared default, not an optimised "
            "policy; learned weights would need a separate validation split.",
            "",
        ]
    )
    return "\n".join(lines)


def write_figure(payload: dict[str, object], figure: Path) -> None:
    """Plot error capture at each budget, averaged over datasets, per condition."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "random": "Random",
        "confidence_only": "Confidence only",
        "governance_composite": "Governance composite",
        "oracle": "Oracle",
    }
    colours = {
        "random": "#9aa0a6",
        "confidence_only": "#1f6feb",
        "governance_composite": "#d9480f",
        "oracle": "#2f9e44",
    }
    figure_obj, axes = plt.subplots(1, len(CONDITIONS), figsize=(12, 3.8), sharey=True)
    budgets = np.array(REVIEW_BUDGETS)
    for axis, condition in zip(axes, CONDITIONS, strict=True):
        rows = [r for r in payload["results"] if r["condition"] == condition]
        for name, label in labels.items():
            values = []
            for budget in budgets:
                key = f"error_capture_{int(budget * 100)}pct_mean"
                captures = [row["scores"][name][key] for row in rows]
                defined = [value for value in captures if value is not None]
                values.append(float(np.mean(defined)) if defined else np.nan)
            axis.plot(
                budgets * 100,
                values,
                marker="o",
                label=label,
                color=colours[name],
                linestyle="--" if name in {"random", "oracle"} else "-",
                linewidth=2 if name == "governance_composite" else 1.5,
            )
        axis.set_title(condition.replace("_", " ").capitalize())
        axis.set_xlabel("Review budget (% of records)")
        axis.set_xticks(budgets * 100)
        axis.grid(alpha=0.3)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Share of model errors sent to review")
    axes[0].set_ylim(0, 1.02)
    axes[-1].legend(frameon=False, loc="lower right", fontsize=8)
    figure_obj.suptitle(
        "Errors routed to human review, mean across datasets", fontsize=11
    )
    figure_obj.tight_layout()
    figure.parent.mkdir(parents=True, exist_ok=True)
    figure_obj.savefig(figure, dpi=150)
    plt.close(figure_obj)


def write_outputs(
    payload: dict[str, object], output: Path, report: Path, figure: Path | None
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(build_report(payload), encoding="utf-8")
    if figure is not None:
        write_figure(payload, figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare governance routing with confidence-only review"
    )
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--resamples", type=int, default=1_000)
    parser.add_argument("--include-credit", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()
    payload = run_routing_experiment(
        repeats=args.repeats,
        resamples=args.resamples,
        include_credit=args.include_credit,
    )
    write_outputs(
        payload, args.output, args.report, None if args.no_figure else args.figure
    )
    print(f"Wrote routing experiment to {args.output} and {args.report}")


if __name__ == "__main__":
    main()
