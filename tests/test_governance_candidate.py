import numpy as np
import pytest

from trustlens import governance
from trustlens.governance_candidate import (
    CANDIDATE_STATUS,
    allocate_batch,
    summarise_allocations,
)


def _inputs():
    probabilities = np.array([0.05, 0.9, 0.21, 0.5, 0.1, 0.3, 0.02, 0.8, 0.4, 0.15])
    scores = np.arange(10, dtype=float)
    ood = np.zeros(10, dtype=bool)
    ood[[9, 8, 2]] = True
    return probabilities, scores, ood


def test_locked_policy_is_untouched() -> None:
    assert CANDIDATE_STATUS == "candidate_not_locked"
    assert governance.GOVERNED_DECISION_THRESHOLD == 0.20


def test_drift_pauses_everything() -> None:
    allocations = allocate_batch(
        *_inputs(),
        drift_auc=0.75,
        review_budget=0.2,
        ood_capacity=0.1,
        router="confidence_only",
    )
    assert {a.queue for a in allocations} == {"pause_system"}


def test_ood_uses_separate_capacity_and_budget_is_preserved() -> None:
    allocations = allocate_batch(
        *_inputs(),
        drift_auc=0.5,
        review_budget=0.2,
        ood_capacity=0.2,
        router="learned_router",
    )
    counts = summarise_allocations(allocations)
    assert counts["ood_audit_queue"] == 2
    assert counts["human_review"] == 2
    assert allocations[9].queue == allocations[8].queue == "ood_audit_queue"
    assert allocations[7].queue == allocations[6].queue == "human_review"
    assert "queue was full" in allocations[2].reason
    assert all(a.router == "learned_router" for a in allocations)


def test_unreviewed_high_risk_is_never_an_adverse_decision() -> None:
    allocations = allocate_batch(
        *_inputs(),
        drift_auc=0.5,
        review_budget=0.0,
        ood_capacity=0.0,
        router="confidence_only",
    )
    assert "never an automatic adverse decision" in allocations[1].reason
    assert summarise_allocations(allocations)["continue_with_monitoring"] == 10


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"drift_auc": 2.0}, "drift_auc"),
        ({"review_budget": 1.5}, "review_budget"),
        ({"ood_capacity": -0.1}, "ood_capacity"),
        ({"router": "random"}, "router"),
    ],
)
def test_validation(kwargs, message) -> None:
    arguments = {
        "drift_auc": 0.5,
        "review_budget": 0.2,
        "ood_capacity": 0.1,
        "router": "confidence_only",
    } | kwargs
    with pytest.raises(ValueError, match=message):
        allocate_batch(*_inputs(), **arguments)
    with pytest.raises(ValueError, match="same length"):
        allocate_batch(
            np.zeros(2),
            np.zeros(3),
            np.zeros(2, dtype=bool),
            **{
                "drift_auc": 0.5,
                "review_budget": 0.2,
                "ood_capacity": 0.1,
                "router": "confidence_only",
            },
        )
