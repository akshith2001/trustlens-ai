"""Evaluate imperfect human review on the existing TrustLens holdout."""

import argparse
import csv
from pathlib import Path

import numpy as np

from trustlens.data import load_credit_dataset
from trustlens.evaluation import FALSE_NEGATIVE_COST, FALSE_POSITIVE_COST
from trustlens.final_evaluation import generate_locked_predictions
from trustlens.governance import GOVERNED_DECISION_THRESHOLD
from trustlens.review_policy import select_review_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local UCI South German Credit ZIP")
    parser.add_argument("output", type=Path, help="Output CSV")
    args = parser.parse_args()
    if not args.archive.is_file():
        parser.error("supply an existing dataset archive")
    _, target, probabilities, predictions = generate_locked_predictions(
        load_credit_dataset(args.archive)
    )
    labels = target.to_numpy()
    wrong = predictions != labels
    flip_cost = np.where(predictions == 1, FALSE_NEGATIVE_COST, FALSE_POSITIVE_COST)
    current_cost = np.where(labels == 1, FALSE_NEGATIVE_COST, FALSE_POSITIVE_COST)
    baseline = int(current_cost[wrong].sum())

    # At a common correction probability and common harmful override probability,
    # these two sums give the exact conditional expectation for each policy.
    rows = []
    for budget in (0.1, 0.2, 0.3):
        near = select_review_cases(probabilities, GOVERNED_DECISION_THRESHOLD, budget)
        n = int(near.sum())
        random_fraction = n / len(labels)
        for policy, corrected, introduced in (
            (
                "threshold_proximity",
                current_cost[near & wrong].sum(),
                flip_cost[near & ~wrong].sum(),
            ),
            (
                "uniform_random_expected",
                random_fraction * baseline,
                random_fraction * flip_cost[~wrong].sum(),
            ),
        ):
            for correction in (0.25, 0.5, 0.75):
                for override in (0.0, 0.05, 0.10, 0.20):
                    rows.append(
                        {
                            "policy": policy,
                            "review_budget": budget,
                            "cases_reviewed": n,
                            "baseline_cost": baseline,
                            "fixable_cost": corrected,
                            "cost_at_risk": introduced,
                            "p_correct_wrong": correction,
                            "p_override_correct": override,
                            "expected_final_cost": baseline
                            - correction * corrected
                            + override * introduced,
                        }
                    )
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
