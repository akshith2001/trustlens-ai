import numpy as np
import pytest

from trustlens.evaluation import evaluate_predictions


def test_evaluation_counts_errors_and_weighted_cost() -> None:
    actual = np.array([0, 0, 1, 1])
    predicted = np.array([0, 1, 0, 1])

    metrics = evaluate_predictions(actual, predicted)

    assert metrics.true_negatives == 1
    assert metrics.false_positives == 1
    assert metrics.false_negatives == 1
    assert metrics.true_positives == 1
    assert metrics.weighted_error_cost == 6
    assert metrics.accuracy == 0.5


def test_evaluation_uses_only_observed_classes_for_balanced_accuracy() -> None:
    metrics = evaluate_predictions(np.array([1, 1]), np.array([1, 0]))
    assert metrics.balanced_accuracy == 0.5
    assert metrics.weighted_error_cost == 5


def test_evaluation_rejects_empty_or_nonbinary_input() -> None:
    with pytest.raises(ValueError, match="nonempty aligned"):
        evaluate_predictions(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="binary labels"):
        evaluate_predictions(np.array([0, 1]), np.array([1, 2]))
