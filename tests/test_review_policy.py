import numpy as np
import pandas as pd
import pytest

from trustlens import review_policy
from trustlens.data import CreditDataset
from trustlens.review_policy import select_review_cases


def test_review_policy_selects_probabilities_closest_to_threshold() -> None:
    probabilities = np.array([0.05, 0.19, 0.21, 0.80])

    selected = select_review_cases(probabilities, threshold=0.20, review_budget=0.5)

    assert selected.tolist() == [False, True, True, False]


def test_review_policy_breaks_exact_ties_by_input_order() -> None:
    probabilities = np.full(32, 0.5)

    selected = select_review_cases(probabilities, threshold=0.5, review_budget=0.25)

    assert np.flatnonzero(selected).tolist() == list(range(8))


@pytest.mark.parametrize("probabilities", [[float("nan")], [1.1], [[0.5]]])
def test_review_policy_rejects_invalid_probability_arrays(probabilities) -> None:
    with pytest.raises(ValueError, match="one-dimensional array"):
        select_review_cases(np.array(probabilities), threshold=0.5, review_budget=0.25)


@pytest.mark.parametrize(
    ("actual", "expected_reduction"), [([0, 1], 0.0), ([1, 0], 1.0)]
)
def test_review_analysis_handles_zero_cost_and_full_review(
    monkeypatch: pytest.MonkeyPatch, actual: list[int], expected_reduction: float
) -> None:
    labels = np.array(actual)
    probabilities = np.array([0.25, 0.75])
    monkeypatch.setattr(
        review_policy,
        "out_of_fold_probabilities",
        lambda *args, **kwargs: (labels, None, probabilities),
    )
    monkeypatch.setattr(
        review_policy, "select_cost_sensitive_threshold", lambda *args: (0.5, None)
    )
    dataset = CreditDataset(
        features=pd.DataFrame(index=range(len(labels))), target=pd.Series(labels)
    )

    (result,) = review_policy.analyse_review_budgets(dataset, budgets=(0.9,))

    assert result.records_reviewed == 2
    assert result.automated_coverage == 0.0
    assert result.remaining_weighted_error_cost == 0
    assert result.potential_cost_reduction == expected_reduction
