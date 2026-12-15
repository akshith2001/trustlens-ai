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

SCHEMA_VERSION = "1.1"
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
# Exploratory routers, added after the primary result was known. They are
# reported separately and never change the primary tables or verdicts.
EXPLORATORY_SCORES = ("learned_router", "ood_gate_then_confidence")
OOD_GATE_PERCENTILE = 0.95  # matches the 5% contamination used in trustlens.ood
# (reviewer detection rate, rate at which reviewers overturn correct outputs)
REVIEWER_SCENARIOS = ((1.0, 0.0), (0.8, 0.0), (0.6, 0.0), (0.8, 0.1), (0.6, 0.1))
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
    primary_misfit: float = float("nan")
    adaptive_choice: str = "confidence_only"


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


def credit_routing_dataset(cache_path: Path | None = None) -> RoutingDataset:
    """Load South German Credit with the governed threshold and exclusions.

    Requires network access on first use unless ``cache_path`` points to the
    downloaded UCI archive; the archive checksum is verified by
    :func:`trustlens.data.load_credit_dataset` either way.
    """

    import pandas as pd

    from trustlens.data import load_credit_dataset
    from trustlens.features import CATEGORICAL_FEATURES, GOVERNED_EXCLUDED_FEATURES
    from trustlens.governance import GOVERNED_DECISION_THRESHOLD

    dataset = load_credit_dataset(cache_path)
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


def _learned_router(
    reference: dict[str, np.ndarray],
    calibration_errors: np.ndarray,
    test_percentiles: dict[str, np.ndarray],
    *,
    fallback: np.ndarray,
) -> np.ndarray:
    """Fit an error predictor on the calibration split only (exploratory).

    The router never sees test labels. If the calibration split has fewer than
    five errors or no correct predictions, it falls back to confidence ranking.
    """

    design = _router_design(reference, reference)
    router = _fit_router(design, calibration_errors)
    if router is None:
        return fallback
    test_design = np.column_stack([test_percentiles[name] for name in ROUTER_SIGNALS])
    return router.predict_proba(test_design)[:, 1]


ROUTER_SIGNALS = ("margin", "ood", "disagreement")


def _router_design(
    reference: dict[str, np.ndarray], values: dict[str, np.ndarray]
) -> np.ndarray:
    return np.column_stack(
        [_percentile(reference[name], values[name]) for name in ROUTER_SIGNALS]
    )


def _fit_router(design: np.ndarray, errors: np.ndarray):
    """Fit the error-predicting router, or return None if errors are too few."""

    if errors.sum() < 5 or errors.all():
        return None
    return LogisticRegression(max_iter=1_000).fit(design, errors)


def choose_adaptive_router(
    reference: dict[str, np.ndarray],
    calibration_errors: np.ndarray,
    seed: int,
    budget: float = PRIMARY_BUDGET,
) -> str:
    """Pick confidence or the learned router using calibration data only.

    The calibration split is halved; a router fitted on one half is compared
    with confidence ranking on the other half, both ways round. The learned
    router is chosen only if its mean error capture is higher.
    """

    design = _router_design(reference, reference)
    margin = reference["margin"]
    generator = np.random.default_rng(seed)
    order = generator.permutation(len(calibration_errors))
    halves = (order[: len(order) // 2], order[len(order) // 2 :])
    gains = []
    for fit_index, score_index in (halves, halves[::-1]):
        router = _fit_router(design[fit_index], calibration_errors[fit_index])
        if router is None or calibration_errors[score_index].sum() == 0:
            return "confidence_only"
        learned = router.predict_proba(design[score_index])[:, 1]
        errors = calibration_errors[score_index]
        gains.append(
            error_capture(errors, learned, budget)
            - error_capture(errors, margin[score_index], budget)
        )
    return "learned_router" if np.mean(gains) > 0 else "confidence_only"


PRIMARY_MODELS = ("calibrated_forest", "logistic", "uncalibrated_boosting")
# Boosting capacity ladder: rung -> (max_depth, max_iter).
BOOSTING_LADDER = {1: (1, 10), 2: (2, 30), 3: (3, 60), 4: (6, 150), 5: (None, 300)}


def _primary_model(name: str, templates: dict[str, object]):
    """Return the model whose probabilities define predictions and confidence."""

    if name == "calibrated_forest":
        return CalibratedClassifierCV(
            estimator=clone(templates["forest"]), method="sigmoid", cv=3
        )
    if name == "logistic":
        return clone(templates["logistic"])
    if name == "uncalibrated_boosting":
        return clone(templates["boosting"])
    if name.startswith("boosting_capacity_"):
        depth, iterations = BOOSTING_LADDER[
            int(name.removeprefix("boosting_capacity_"))
        ]
        return clone(templates["boosting"]).set_params(
            max_depth=depth, max_iter=iterations, learning_rate=0.1
        )
    if name.startswith("forest_depth_"):
        depth_text = name.removeprefix("forest_depth_")
        depth = None if depth_text == "full" else int(depth_text)
        forest = clone(templates["forest"]).set_params(max_depth=depth)
        return CalibratedClassifierCV(estimator=forest, method="sigmoid", cv=3)
    raise ValueError(f"unknown primary model: {name}")


def run_repeat(
    dataset: RoutingDataset,
    condition: str,
    seed: int,
    primary_model: str = "calibrated_forest",
) -> RepeatOutcome:
    """Fit on train, reference signals on calibration, score the test split."""

    from sklearn.metrics import balanced_accuracy_score, brier_score_loss

    train_x, calibration_x, test_x, train_y, calibration_y, test_y = (
        split_for_condition(dataset.features, dataset.target, condition, seed)
    )
    family_templates = _models(seed)
    primary = _primary_model(primary_model, family_templates).fit(train_x, train_y)
    family = {
        name: clone(template).fit(train_x, train_y)
        for name, template in family_templates.items()
    }
    scaler = StandardScaler().fit(train_x)
    detector = IsolationForest(n_estimators=200, random_state=seed, n_jobs=1).fit(
        scaler.transform(train_x)
    )

    calibration_probability, reference = _signals(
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
    scores["learned_router"] = _learned_router(
        reference,
        (calibration_probability >= dataset.threshold).astype(int) != calibration_y,
        percentiles,
        fallback=scores["confidence_only"],
    )
    margin_rank = _percentile(reference["margin"], raw["margin"])
    scores["ood_gate_then_confidence"] = (
        percentiles["ood"] >= OOD_GATE_PERCENTILE
    ).astype(float) + margin_rank
    calibration_errors = (calibration_probability >= dataset.threshold).astype(
        int
    ) != calibration_y
    adaptive_choice = choose_adaptive_router(reference, calibration_errors, seed)
    scores["adaptive_router"] = scores[adaptive_choice]
    family_brier = [
        brier_score_loss(calibration_y, model.predict_proba(calibration_x)[:, 1])
        for model in family.values()
    ]
    misfit = brier_score_loss(calibration_y, calibration_probability) - min(
        family_brier
    )
    return RepeatOutcome(
        primary_misfit=float(misfit),
        adaptive_choice=adaptive_choice,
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


def residual_error_rate_after_review(
    errors: np.ndarray,
    score: np.ndarray,
    budget: float,
    detection: float,
    false_overturn: float,
) -> float:
    """Expected error rate after an imperfect reviewer handles routed records.

    A routed error is corrected with probability ``detection``; a routed correct
    output is wrongly overturned with probability ``false_overturn``.
    """

    routed = _review_mask(score, budget)
    remaining = (
        errors[~routed].sum()
        + (1 - detection) * errors[routed].sum()
        + false_overturn * (~errors[routed]).sum()
    )
    return float(remaining / len(errors))


def _capture_stat(values: list[float], statistic=np.mean) -> float | None:
    """Summarize only repeats where error capture is defined."""
    defined = [value for value in values if np.isfinite(value)]
    return round(float(statistic(defined)), 6) if defined else None


def _repeat_interval(values: list[float]) -> list[float] | None:
    """Descriptive t-interval across repeats with a defined comparison."""

    from scipy.stats import t

    array = np.asarray(values, dtype=float)
    array = array[~np.isnan(array)]
    if len(array) < 2:
        return None
    half = t.ppf(0.975, len(array) - 1) * array.std(ddof=1) / np.sqrt(len(array))
    return [round(float(array.mean() - half), 6), round(float(array.mean() + half), 6)]


def _paired_bootstrap(
    outcomes: list[RepeatOutcome],
    statistic,
    challenger: str,
    baseline: str,
    resamples: int,
    seed: int,
) -> list[float] | None:
    """Paired interval across bootstrap draws with a defined difference."""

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
            differences.append(float(np.mean(defined)))
    if not differences:
        return None
    return [round(float(value), 6) for value in np.percentile(differences, [2.5, 97.5])]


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
            entry[f"error_capture_{key}_mean"] = _capture_stat(captures)
            entry[f"error_capture_{key}_sd"] = _capture_stat(captures, np.std)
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
            "error_capture_difference_ci95": capture_ci,
            "aurc_difference": round(
                scores[challenger]["aurc_mean"]
                - scores["confidence_only"]["aurc_mean"],
                6,
            ),
            "aurc_difference_ci95": aurc_ci,
        }
    primary_capture = capture_at(PRIMARY_BUDGET)
    for challenger, comparison in comparisons.items():
        comparison["error_capture_difference_repeat_ci95"] = _repeat_interval(
            [
                primary_capture(o.errors, o.scores[challenger])
                - primary_capture(o.errors, o.scores["confidence_only"])
                for o in outcomes
            ]
        )

    exploratory = {}
    for name in EXPLORATORY_SCORES:
        differences = [
            primary_capture(o.errors, o.scores[name])
            - primary_capture(o.errors, o.scores["confidence_only"])
            for o in outcomes
        ]
        exploratory[name] = {
            "error_capture_mean": _capture_stat(
                [primary_capture(o.errors, o.scores[name]) for o in outcomes]
            ),
            "error_capture_difference": _capture_stat(differences),
            "error_capture_difference_repeat_ci95": _repeat_interval(differences),
            "aurc_difference": round(
                float(
                    np.mean(
                        [
                            aurc(o.errors, o.scores[name])
                            - aurc(o.errors, o.scores["confidence_only"])
                            for o in outcomes
                        ]
                    )
                ),
                6,
            ),
        }

    reviewer = []
    for detection, false_overturn in REVIEWER_SCENARIOS:
        row = {
            "detection": detection,
            "false_overturn": false_overturn,
            "no_review": round(float(np.mean([o.errors.mean() for o in outcomes])), 6),
        }
        for name in ("confidence_only", "governance_composite", *EXPLORATORY_SCORES):
            row[name] = round(
                float(
                    np.mean(
                        [
                            residual_error_rate_after_review(
                                o.errors,
                                o.scores[name],
                                PRIMARY_BUDGET,
                                detection,
                                false_overturn,
                            )
                            for o in outcomes
                        ]
                    )
                ),
                6,
            )
        reviewer.append(row)

    return {
        "exploratory_vs_confidence_only": exploratory,
        "imperfect_reviewer": reviewer,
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


def regenerated_population_check(repeats: int) -> list[dict[str, object]]:
    """Regenerate each synthetic dataset per repeat (robustness check).

    The primary analysis reuses one dataset per cell, so its intervals reflect
    test-record sampling only. Here every repeat draws a fresh synthetic
    population, so the repeat-level interval also covers data-generation
    variability.
    """

    rows = []
    synthetic_names = [
        d.name for d in offline_datasets() if d.name.startswith("synthetic")
    ]
    capture = lambda o, name: error_capture(  # noqa: E731
        o.errors, o.scores[name], PRIMARY_BUDGET
    )
    for name in synthetic_names:
        for condition in CONDITIONS:
            outcomes = []
            for repeat in range(repeats):
                population = {
                    d.name: d for d in offline_datasets(RANDOM_STATE + 1_000 + repeat)
                }[name]
                outcomes.append(
                    run_repeat(population, condition, RANDOM_STATE + repeat)
                )
            row: dict[str, object] = {"dataset": name, "condition": condition}
            for challenger in ("governance_composite", *EXPLORATORY_SCORES):
                differences = [
                    capture(o, challenger) - capture(o, "confidence_only")
                    for o in outcomes
                ]
                row[challenger] = {
                    "error_capture_difference": _capture_stat(differences),
                    "repeat_ci95": _repeat_interval(differences),
                }
            rows.append(row)
    return rows


def run_routing_experiment(
    *,
    repeats: int = 10,
    resamples: int = 1_000,
    include_credit: bool = False,
    credit_cache: Path | None = None,
    datasets: list[RoutingDataset] | None = None,
    population_check: bool = True,
) -> dict[str, object]:
    """Run every dataset and condition and return a stable JSON payload."""

    if repeats < 2:
        raise ValueError("repeats must be at least 2")
    if resamples < 10:
        raise ValueError("resamples must be at least 10")
    selected = list(datasets) if datasets is not None else offline_datasets()
    if include_credit:
        selected.append(credit_routing_dataset(credit_cache))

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
        "population_check": (
            regenerated_population_check(repeats) if population_check else []
        ),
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
    if not interval or not all(np.isfinite(interval)):
        return "unavailable"
    lower, upper = interval
    if lower > 0:
        return "better"
    if upper < 0:
        return "worse"
    return "no clear difference"


def _exploratory_counts(payload: dict[str, object]) -> dict[str, dict[str, int]]:
    """Count repeat-level verdicts for each exploratory router."""

    counts = {
        name: {"better": 0, "worse": 0, "no clear difference": 0}
        for name in EXPLORATORY_SCORES
    }
    for result in payload["results"]:
        for name, entry in result.get("exploratory_vs_confidence_only", {}).items():
            interval = entry["error_capture_difference_repeat_ci95"]
            if not interval or not all(np.isfinite(interval)):
                continue
            low, high = interval
            verdict = (
                "better" if low > 0 else "worse" if high < 0 else "no clear difference"
            )
            counts[name][verdict] += 1
    return counts


def _interpretation(
    tally: dict[str, int], payload: dict[str, object] | None = None
) -> list[str]:
    """Return the interpretation that matches the observed verdict pattern."""

    if tally.get("unavailable") and not any(
        tally[key] for key in ("better", "worse", "no clear difference")
    ):
        return [
            "## Interpretation",
            "",
            "Error-capture comparisons were unavailable in these results.",
        ]
    if tally["worse"] <= tally["better"]:
        return [
            "## Interpretation",
            "",
            "The blended score was not consistently worse than confidence alone; "
            "see the tables for where it helped.",
        ]
    lines = [
        "## Interpretation",
        "",
        "The hypothesis that blending reliability signals into one routing "
        "score beats confidence alone is **not supported**. Out-of-distribution "
        "and disagreement scores measure how *unusual* a record is, not how "
        "likely the model is to be *wrong*; averaging their percentiles with "
        "the threshold margin dilutes the strongest error signal. Under "
        "covariate shift the gap narrows, which is where unusualness and "
        "error begin to coincide.",
    ]
    counts = _exploratory_counts(payload) if payload else None
    if counts and sum(counts["ood_gate_then_confidence"].values()):
        gate, learned = counts["ood_gate_then_confidence"], counts["learned_router"]
        cells = sum(gate.values())
        lines.extend(
            [
                "",
                "The exploratory analyses sharpen this. A router *learned* from "
                "the calibration split was clearly better than confidence in "
                f"{learned['better']} of {cells} cells and clearly worse in "
                f"{learned['worse']}. Weighting the signals by how well they "
                "predict errors recovers confidence-level performance but adds "
                "nothing measurable beyond it. The OOD-first gate, which mirrors the rule order in "
                f"`trustlens.governance`, was clearly worse in {gate['worse']} of "
                f"{cells} cells, because it spends review capacity on unusual "
                "records that the model usually gets right.",
                "",
                "**Design implication.** Calibrated confidence should decide "
                "which records use the review budget. Individual OOD flags cannot "
                "be justified as a way to find more errors. If they are kept, it "
                "should be for a different reason that needs its own evidence: "
                "for example, catching confidently wrong outputs under severe "
                "shift, or accountability for unsupported inputs. Even then they "
                "should draw on separate review capacity rather than displacing "
                "confidence-ranked cases. The locked v0.4 rules are not changed "
                "here, because changing them would require new development "
                "evidence; this is recorded as a finding for the next locked "
                "release.",
            ]
        )
    lines.extend(
        [
            "",
            "Whether any routing improves *human* decisions remains the question "
            "for the preregistered pilot.",
        ]
    )
    return lines


def _fmt_capture(value: float | None, spec: str = ".3f") -> str:
    return format(value, spec) if value is not None and np.isfinite(value) else "n/a"


def _fmt_interval(interval: list[float] | None, digits: int = 3) -> str:
    if not interval or not all(np.isfinite(interval)):
        return "n/a"
    return f"[{interval[0]:+.{digits}f}, {interval[1]:+.{digits}f}]"


def _robustness_sections(payload: dict[str, object]) -> list[str]:
    """Exploratory, sensitivity and limitation sections of the report."""

    budget = f"{PRIMARY_BUDGET:.0%}"
    lines = [
        "## Exploratory analyses (added after the primary result)",
        "",
        "These routers were added *after* the primary result was known, to probe "
        "the equal-weight limitation. They are hypothesis-generating, do not "
        "change the verdicts above, and need confirmation on fresh data.",
        "",
        "- **Learned router:** a logistic regression trained on the calibration "
        "split to predict model errors from the margin, OOD and disagreement "
        "percentiles. It never sees test labels.",
        "- **OOD gate, then confidence:** the rule structure in "
        "`trustlens.governance`. Records above the 95th OOD percentile are "
        "reviewed first; the remaining budget is filled by confidence ranking.",
        "",
        f"| Dataset | Condition | Router | Capture at {budget} | Δ vs confidence | "
        "Repeat-level 95% CI | AURC Δ |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for result in payload["results"]:
        for name, entry in result.get("exploratory_vs_confidence_only", {}).items():
            lines.append(
                f"| {result['dataset']} | {result['condition']} | {name} | "
                f"{_fmt_capture(entry['error_capture_mean'])} | "
                f"{_fmt_capture(entry['error_capture_difference'], '+.3f')} | "
                f"{_fmt_interval(entry['error_capture_difference_repeat_ci95'])} | "
                f"{entry['aurc_difference']:+.4f} |"
            )

    lines.extend(
        [
            "",
            "## Sensitivity to imperfect reviewers",
            "",
            f"Expected overall error rate after review at a {budget} budget. A "
            "reviewer corrects a routed error with the given detection rate and "
            "wrongly overturns a routed correct output with the given "
            "false-overturn rate. Lower is better; the no-review column is the "
            "model's own error rate.",
            "",
            "| Dataset | Condition | Detection | False overturn | No review | "
            "Confidence only | Governance composite | Learned router | "
            "OOD gate + confidence |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    harmful = 0
    for result in payload["results"]:
        for row in result.get("imperfect_reviewer", []):
            if row["confidence_only"] > row["no_review"]:
                harmful += 1
            lines.append(
                f"| {result['dataset']} | {result['condition']} | "
                f"{row['detection']:.1f} | {row['false_overturn']:.1f} | "
                f"{row['no_review']:.3f} | {row['confidence_only']:.3f} | "
                f"{row['governance_composite']:.3f} | {row['learned_router']:.3f} | "
                f"{row['ood_gate_then_confidence']:.3f} |"
            )
    lines.extend(
        [
            "",
            "Every router sends the same number of records to review, so the "
            "expected error rate after review is lowest for whichever router "
            "routes the most errors, at any detection or false-overturn rate. "
            "Imperfect reviewers shrink the benefit of review but cannot change "
            "the ranking of routers. Review becomes harmful when the share of "
            "routed records that are errors falls below "
            "false-overturn / (detection + false-overturn). "
            + (
                f"That happened for confidence routing in {harmful} scenario rows, "
                "so human review is not automatically protective."
                if harmful
                else "That never happened for confidence routing here, but the "
                "margin shrinks quickly as false overturns rise."
            ),
            "",
        ]
    )

    population = payload.get("population_check", [])
    if population:
        lines.extend(
            [
                "## Regenerated-population check",
                "",
                "Each repeat draws a fresh synthetic population, so the "
                "repeat-level interval also covers data-generation variability, "
                f"not only test sampling. Values are differences in error capture "
                f"at {budget} versus confidence only.",
                "",
                "| Dataset | Condition | Governance composite | 95% CI | "
                "Learned router | 95% CI | OOD gate + confidence | 95% CI |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in population:
            cells = " | ".join(
                f"{_fmt_capture(row[name]['error_capture_difference'], '+.3f')} | "
                f"{_fmt_interval(row[name]['repeat_ci95'])}"
                for name in ("governance_composite", *EXPLORATORY_SCORES)
            )
            lines.append(f"| {row['dataset']} | {row['condition']} | {cells} |")
        lines.append("")

    credit_ran = any(r["dataset"] == "south_german_credit" for r in payload["results"])
    lines.extend(
        [
            "## Limitations and how they were addressed",
            "",
            "| Limitation | Status | What was done |",
            "|---|---|---|",
            "| Error capture assumes a perfect reviewer | Partly addressed | "
            "Imperfect-reviewer sensitivity analysis above. Real reviewer "
            "behaviour still needs the preregistered human-factors pilot. |",
            "| Intervals covered test-record sampling only | Addressed | "
            "Repeat-level intervals for every comparison and a "
            "regenerated-population check for the synthetic datasets. |",
            "| Equal composite weights are not optimised | Addressed "
            "(exploratory) | Learned router fitted on the calibration split, and "
            "the OOD-gate rule used by the governance engine. |",
            "| Mostly synthetic data; no credit-domain routing evidence | "
            + (
                "Addressed | South German Credit is included in this run. |"
                if credit_ran
                else "Open until the CI run completes | CI runs "
                "`trustlens-routing-experiment --include-credit` and uploads the "
                "result as a build artifact; locally, `--credit-cache` accepts a "
                "downloaded, checksum-verified archive. |"
            ),
            "| Exploratory routers were added after seeing results | Open | "
            "Clearly labelled; they must be confirmed on a dataset not used "
            "here before any claim is made. |",
            "| One primary model family (calibrated random forest) | Open | "
            "Results may differ for models with poorer calibration, where "
            "confidence is a weaker error signal. |",
            "| Few errors on the breast-cancer data | Open | Intervals there are "
            "wide; conclusions rest mainly on the synthetic tasks. |",
            "",
        ]
    )
    return lines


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
            _fmt_capture(scores[name][f"error_capture_{key}_mean"])
            for name in ROUTING_SCORES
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
            "95% paired bootstrap intervals over test records. The repeat-level "
            "interval treats each of the repeated splits as one observation, "
            "which is wider and less optimistic. Verdicts use the bootstrap "
            "interval as declared.",
            "",
            "| Dataset | Condition | Challenger | Capture Δ | 95% CI | "
            "Repeat-level 95% CI | AURC Δ | 95% CI | Verdict |",
            "|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    tally = dict.fromkeys(("better", "worse", "no clear difference", "unavailable"), 0)
    for result in payload["results"]:
        for challenger, comparison in result["comparisons_vs_confidence_only"].items():
            aurc_low, aurc_high = comparison["aurc_difference_ci95"]
            verdict = _verdict(comparison)
            if challenger == "governance_composite":
                tally[verdict] += 1
            lines.append(
                f"| {result['dataset']} | {result['condition']} | {challenger} | "
                f"{_fmt_capture(comparison['error_capture_difference'], '+.3f')} | "
                f"{_fmt_interval(comparison['error_capture_difference_ci95'])} | "
                f"{_fmt_interval(comparison.get('error_capture_difference_repeat_ci95'))} | "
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
            *_interpretation(tally, payload),
            "",
        ]
    )
    lines.extend(_robustness_sections(payload))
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
                defined = [
                    value
                    for value in captures
                    if value is not None and np.isfinite(value)
                ]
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
    parser.add_argument(
        "--credit-cache",
        type=Path,
        default=None,
        help="Path to a downloaded UCI South German Credit archive (checksum-verified)",
    )
    parser.add_argument(
        "--skip-population-check",
        action="store_true",
        help="Skip the regenerated-synthetic-population robustness check",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()
    payload = run_routing_experiment(
        repeats=args.repeats,
        resamples=args.resamples,
        include_credit=args.include_credit or args.credit_cache is not None,
        credit_cache=args.credit_cache,
        population_check=not args.skip_population_check,
    )
    write_outputs(
        payload, args.output, args.report, None if args.no_figure else args.figure
    )
    print(f"Wrote routing experiment to {args.output} and {args.report}")


if __name__ == "__main__":
    main()
