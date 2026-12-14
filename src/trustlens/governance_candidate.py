"""Candidate governance policy informed by the routing studies (NOT locked).

The locked rules in :mod:`trustlens.governance` remain the policy of record.
This module turns the findings of the v0.5–v0.8 routing studies into an
explicit, testable candidate for the next locked release. It must not replace
the locked policy until it has been evaluated on development data from the
target domain, under its own preregistration.

What changes, and why:

1. **System-level drift still pauses everything.** Unchanged.
2. **Individual OOD records go to a separate audit queue** with its own
   capacity instead of using up the human-review budget. An OOD-first gate
   caught fewer errors in 23 of 25 confirmation cells.
3. **The review budget is filled by the adaptive router's ranking.** This is
   confidence ranking unless calibration data show that the learned combination
   of signals routes more errors; that policy was never worse than confidence in
   59 preregistered cells.
4. **Every record keeps a reason and the router that ranked it,** so audits can
   see why a case was or was not reviewed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trustlens.governance import GOVERNED_DECISION_THRESHOLD

CANDIDATE_STATUS = "candidate_not_locked"
DRIFT_PAUSE_AUC = 0.70
QUEUES = (
    "pause_system",
    "ood_audit_queue",
    "human_review",
    "continue_with_monitoring",
)


@dataclass(frozen=True)
class Allocation:
    queue: str
    reason: str
    router: str


def allocate_batch(
    probabilities: np.ndarray,
    routing_scores: np.ndarray,
    is_out_of_distribution: np.ndarray,
    *,
    drift_auc: float,
    review_budget: float,
    ood_capacity: float,
    router: str,
    threshold: float = GOVERNED_DECISION_THRESHOLD,
) -> list[Allocation]:
    """Allocate one batch of records to governance queues.

    ``routing_scores`` must rank records from most to least in need of review
    (larger means review first), as produced by the chosen router.
    ``review_budget`` and ``ood_capacity`` are shares of the batch.
    """

    probabilities = np.asarray(probabilities, dtype=float)
    routing_scores = np.asarray(routing_scores, dtype=float)
    is_ood = np.asarray(is_out_of_distribution, dtype=bool)
    n = len(probabilities)
    if not (len(routing_scores) == len(is_ood) == n):
        raise ValueError("all inputs must have the same length")
    if not 0.0 <= drift_auc <= 1.0:
        raise ValueError("drift_auc must be between 0 and 1")
    for name, value in {
        "review_budget": review_budget,
        "ood_capacity": ood_capacity,
    }.items():
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1")
    if router not in {"confidence_only", "learned_router"}:
        raise ValueError("router must be confidence_only or learned_router")

    if drift_auc >= DRIFT_PAUSE_AUC:
        return [
            Allocation(
                "pause_system",
                "Population shift reached the drift trigger (AUC >= 0.70).",
                router,
            )
            for _ in range(n)
        ]

    queue = np.full(n, "continue_with_monitoring", dtype=object)
    reasons = np.full(
        n,
        "Not selected for review within the budget; monitoring continues.",
        dtype=object,
    )

    ood_index = np.flatnonzero(is_ood)
    ood_slots = int(round(n * ood_capacity))
    ood_order = ood_index[np.argsort(-routing_scores[ood_index], kind="stable")]
    queue[ood_order[:ood_slots]] = "ood_audit_queue"
    reasons[ood_order[:ood_slots]] = (
        "Outside the model's supported data; audited separately from the review budget."
    )
    overflow = ood_order[ood_slots:]

    review_slots = int(round(n * review_budget))
    candidates = np.flatnonzero(queue == "continue_with_monitoring")
    ranked = candidates[np.argsort(-routing_scores[candidates], kind="stable")]
    selected = ranked[:review_slots]
    queue[selected] = "human_review"
    reasons[selected] = f"Ranked for review by {router.replace('_', ' ')}."
    high_risk_unreviewed = (queue == "continue_with_monitoring") & (
        probabilities >= threshold
    )
    reasons[high_risk_unreviewed] = (
        "Higher-risk warning not reviewed within the budget; never an automatic "
        "adverse decision."
    )
    for index in overflow:
        if queue[index] == "continue_with_monitoring":
            reasons[index] = (
                "Outside supported data but the OOD audit queue was full; "
                "escalate capacity."
            )

    return [
        Allocation(str(q), str(r), router) for q, r in zip(queue, reasons, strict=True)
    ]


def summarise_allocations(allocations: list[Allocation]) -> dict[str, int]:
    counts = {name: 0 for name in QUEUES}
    for allocation in allocations:
        counts[allocation.queue] += 1
    return counts
