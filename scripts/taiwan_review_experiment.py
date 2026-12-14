"""Repeat the TrustLens routing experiment on UCI Taiwan credit default.

Install numpy, pandas, scikit-learn and (for the optional XLS input) xlrd.
Usage: python taiwan_review_experiment.py data.csv output_directory
Source CSV: https://archive.ics.uci.edu/static/public/350/data.csv
The UCI Excel workbook is also supported.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

SEED = 42
SPLIT_SEEDS = (42, 7, 19, 73, 101, 2027)
THRESHOLD = 1 / 6


def load_taiwan(path):
    """Accept the UCI repository's CSV export or its original workbook."""
    if path.suffix.lower() == ".xls":
        frame = pd.read_excel(path, header=1)
        features = frame.drop(
            columns=[
                "ID",
                "SEX",
                "EDUCATION",
                "MARRIAGE",
                "AGE",
                "default payment next month",
            ]
        )
        target = frame["default payment next month"]
    else:
        frame = pd.read_csv(path)
        features = frame.loc[:, ["X1", *[f"X{i}" for i in range(6, 24)]]]
        target = frame["Y"]
    if features.shape != (30_000, 19) or set(target.unique()) != {0, 1}:
        raise ValueError("Expected the original 30,000-record UCI benchmark.")
    if features.isna().any().any() or target.isna().any():
        raise ValueError("Unexpected missing data in the benchmark.")
    return features, target


def evaluate_policy(labels, probabilities, decisions):
    wrong = labels != decisions
    ranked = np.argsort(np.abs(probabilities - THRESHOLD), kind="stable")
    rows = []
    for ratio in (1, 2, 5, 10):
        error_cost = np.where(labels == 1, ratio, 1)
        override_cost = np.where(decisions == 1, ratio, 1)
        baseline = error_cost[wrong].sum()
        for budget in (0.1, 0.2, 0.3):
            count = round(budget * len(labels))
            picked = ranked[:count]
            fraction = count / len(labels)
            for policy, recoverable, exposed in (
                (
                    "threshold_proximity",
                    error_cost[picked][wrong[picked]].sum(),
                    override_cost[picked][~wrong[picked]].sum(),
                ),
                (
                    "uniform_random_expected",
                    fraction * baseline,
                    fraction * override_cost[~wrong].sum(),
                ),
            ):
                for fix in (0.25, 0.5, 0.75):
                    for harm in (0.0, 0.05, 0.1, 0.2):
                        rows.append(
                            {
                                "fn_fp_cost_ratio": ratio,
                                "review_budget": budget,
                                "cases_reviewed": count,
                                "policy": policy,
                                "p_correct_wrong": fix,
                                "p_override_correct": harm,
                                "baseline_cost": baseline,
                                "fixable_cost": recoverable,
                                "cost_at_risk": exposed,
                                "expected_final_cost": baseline
                                - fix * recoverable
                                + harm * exposed,
                            }
                        )
    return pd.DataFrame(rows)


def difficulty_stress_test(labels, probabilities, decisions):
    """Keep workload fixed while varying reviewer skill near the threshold."""
    wrong = labels != decisions
    distance_order = np.argsort(np.abs(probabilities - THRESHOLD), kind="stable")
    count = round(0.2 * len(labels))
    difficulty = np.zeros(len(labels), dtype=bool)
    difficulty[distance_order[:count]] = True
    false_negative_cost = 5
    existing_cost = np.where(labels == 1, false_negative_cost, 1) * wrong
    override_cost = np.where(decisions == 1, false_negative_cost, 1) * ~wrong
    predicted_error = np.where(decisions == 1, 1 - probabilities, probabilities)
    predicted_error_cost = np.where(decisions == 1, 1, false_negative_cost)
    predicted_override_cost = np.where(decisions == 1, false_negative_cost, 1)

    rows = []
    fixed_value = (
        0.50 * predicted_error * predicted_error_cost
        - 0.10 * (1 - predicted_error) * predicted_override_cost
    )
    fixed_order = np.argsort(-fixed_value, kind="stable")
    for scenario, near_fix, near_harm in (
        ("constant", 0.50, 0.10),
        ("moderate_penalty", 0.35, 0.15),
        ("strong_penalty", 0.20, 0.20),
    ):
        fix = np.where(difficulty, near_fix, 0.50)
        harm = np.where(difficulty, near_harm, 0.10)
        realized_gain = fix * existing_cost - harm * override_cost
        estimated_gain = (
            fix * predicted_error * predicted_error_cost
            - harm * (1 - predicted_error) * predicted_override_cost
        )
        value_order = np.argsort(-estimated_gain, kind="stable")
        for policy, gain in (
            ("threshold_proximity", realized_gain[distance_order[:count]].sum()),
            ("uniform_random_expected", realized_gain.mean() * count),
            ("estimated_cost_reduction", realized_gain[value_order[:count]].sum()),
            ("estimated_cost_fixed_rates", realized_gain[fixed_order[:count]].sum()),
        ):
            rows.append(
                {
                    "scenario": scenario,
                    "near_fix": near_fix,
                    "near_harm": near_harm,
                    "policy": policy,
                    "cases_reviewed": count,
                    "expected_final_cost": existing_cost.sum() - gain,
                    "baseline_cost": existing_cost.sum(),
                }
            )
    return pd.DataFrame(rows)


def fit_split(features, target, split_seed):
    development, test = train_test_split(
        np.arange(len(target)),
        test_size=0.2,
        random_state=split_seed,
        stratify=target,
    )
    training, calibration = train_test_split(
        development,
        test_size=0.25,
        random_state=split_seed,
        stratify=target.iloc[development],
    )
    forest = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=10,
        random_state=SEED,
        n_jobs=2,
    )
    forest.fit(features.iloc[training], target.iloc[training])
    model = CalibratedClassifierCV(FrozenEstimator(forest), method="sigmoid")
    model.fit(features.iloc[calibration], target.iloc[calibration])
    probabilities = model.predict_proba(features.iloc[test])[:, 1]
    labels = target.iloc[test].to_numpy()
    decisions = (probabilities >= THRESHOLD).astype(int)

    return (
        labels,
        probabilities,
        decisions,
        (len(training), len(calibration), len(test)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--check-splits",
        action="store_true",
        help="Also evaluate five additional stratified splits.",
    )
    args = parser.parse_args()
    features, target = load_taiwan(args.input)
    labels, probabilities, decisions, split_sizes = fit_split(features, target, SEED)
    tn, fp, fn, tp = confusion_matrix(labels, decisions, labels=[0, 1]).ravel()
    results = evaluate_policy(labels, probabilities, decisions)
    metadata = {
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "split_seed": SEED,
        "train": split_sizes[0],
        "calibration": split_sizes[1],
        "test": split_sizes[2],
        "test_positives": int(labels.sum()),
        "predictors": features.shape[1],
        "threshold": THRESHOLD,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "brier": brier_score_loss(labels, probabilities),
        "roc_auc": roc_auc_score(labels, probabilities),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "taiwan_review_results.csv", index=False)
    (args.output_dir / "taiwan_run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    difficulty_stress_test(labels, probabilities, decisions).to_csv(
        args.output_dir / "taiwan_difficulty_stress.csv",
        index=False,
    )
    if args.check_splits:
        checks = []
        for seed in SPLIT_SEEDS:
            if seed == SEED:
                predictions = labels, probabilities, decisions
            else:
                predictions = fit_split(features, target, seed)[:3]
            check = difficulty_stress_test(*predictions)
            check.insert(0, "split_seed", seed)
            checks.append(check)
        pd.concat(checks, ignore_index=True).to_csv(
            args.output_dir / "taiwan_split_consistency.csv",
            index=False,
        )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
