import json
import sys

import numpy as np
import pytest
from sklearn.datasets import make_classification

from trustlens import routing_experiment as routing
from trustlens.routing_experiment import (
    CONDITIONS,
    ROUTING_SCORES,
    RoutingDataset,
    aurc,
    automated_error_rate,
    build_report,
    error_capture,
    run_repeat,
    run_routing_experiment,
    split_for_condition,
    write_outputs,
)


class _Dataset(RoutingDataset):
    def features_target(self):
        return self.features, self.target


def _small_dataset() -> _Dataset:
    features, target = make_classification(
        n_samples=400, n_features=6, n_informative=3, flip_y=0.1, random_state=0
    )
    return _Dataset(
        name="tiny", features=features, target=target, threshold=0.5, description="t"
    )


def test_error_capture_and_automated_error_rate() -> None:
    errors = np.array([True, False, True, False, False])
    score = np.array([0.9, 0.1, 0.8, 0.2, 0.3])
    assert error_capture(errors, score, 0.4) == 1.0
    assert automated_error_rate(errors, score, 0.4) == 0.0
    assert error_capture(errors, -score, 0.4) == 0.0
    assert np.isnan(error_capture(np.zeros(3, dtype=bool), score[:3], 0.3))
    assert automated_error_rate(errors, score, 1.0) == 0.0


def test_aurc_rewards_ranking_errors_last() -> None:
    errors = np.array([False, False, True, True])
    good = np.array([0.0, 0.1, 0.8, 0.9])
    bad = -good
    assert aurc(errors, good) < aurc(errors, bad)
    assert aurc(np.zeros(4, dtype=bool), good) == 0.0


@pytest.mark.parametrize("condition", CONDITIONS)
def test_splits_are_disjoint_and_sized(condition: str) -> None:
    dataset = _small_dataset()
    parts = split_for_condition(dataset.features, dataset.target, condition, 1)
    train_x, calibration_x, test_x, train_y, calibration_y, test_y = parts
    assert len(train_x) == len(train_y) > len(calibration_x) == len(calibration_y)
    assert len(test_x) == len(test_y) > 0
    if condition == "in_distribution":
        rows = {tuple(row) for row in train_x}
        assert not rows & {tuple(row) for row in test_x}


def test_unknown_condition_is_rejected() -> None:
    dataset = _small_dataset()
    with pytest.raises(ValueError, match="unknown condition"):
        split_for_condition(dataset.features, dataset.target, "bogus", 0)


def test_repeat_produces_every_score_and_oracle_is_perfect() -> None:
    outcome = run_repeat(_small_dataset(), "in_distribution", 3)
    assert set(outcome.scores) == set(ROUTING_SCORES) | set(
        routing.EXPLORATORY_SCORES
    ) | {"adaptive_router"}
    assert all(len(v) == len(outcome.errors) for v in outcome.scores.values())
    budget = outcome.errors.mean()
    assert error_capture(outcome.errors, outcome.scores["oracle"], budget) == 1.0


def test_experiment_payload_report_and_figure(tmp_path) -> None:
    payload = run_routing_experiment(
        repeats=2, resamples=10, datasets=[_small_dataset()], population_check=False
    )
    assert payload["schema_version"] == "1.1"
    first = payload["results"][0]
    assert set(first["exploratory_vs_confidence_only"]) == set(
        routing.EXPLORATORY_SCORES
    )
    assert len(first["imperfect_reviewer"]) == len(routing.REVIEWER_SCENARIOS)
    assert len(payload["results"]) == len(CONDITIONS)
    comparisons = payload["results"][0]["comparisons_vs_confidence_only"]
    assert set(comparisons) == {
        "margin_plus_ood",
        "margin_plus_disagreement",
        "governance_composite",
    }
    lower, upper = comparisons["governance_composite"]["error_capture_difference_ci95"]
    assert lower <= upper
    output, report, figure = (
        tmp_path / "r.json",
        tmp_path / "r.md",
        tmp_path / "r.png",
    )
    write_outputs(payload, output, report, figure)
    assert json.loads(output.read_text())["repeats"] == 2
    text = report.read_text()
    assert "Limitations and how they were addressed" in text
    assert "Exploratory analyses" in text and "imperfect reviewers" in text
    assert figure.stat().st_size > 0
    assert "dataset-condition cells" in build_report(payload)


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="repeats"):
        run_routing_experiment(repeats=1)
    with pytest.raises(ValueError, match="resamples"):
        run_routing_experiment(resamples=5)


def test_verdicts() -> None:
    assert routing._verdict({"error_capture_difference_ci95": [0.01, 0.1]}) == "better"
    assert routing._verdict({"error_capture_difference_ci95": [-0.2, -0.1]}) == "worse"
    assert (
        routing._verdict({"error_capture_difference_ci95": [-0.1, 0.1]})
        == "no clear difference"
    )


def test_offline_datasets_are_binary() -> None:
    for dataset in routing.offline_datasets():
        assert set(np.unique(dataset.target)) == {0, 1}
        assert len(dataset.features) == len(dataset.target)


def test_credit_dataset_uses_governed_threshold(monkeypatch) -> None:
    import pandas as pd

    from trustlens import data
    from trustlens.data import CreditDataset

    features = pd.DataFrame(
        {
            "duration_months": [6, 12, 24, 36],
            "credit_amount": [1000, 2000, 3000, 4000],
            "purpose": [1, 2, 1, 3],
            "personal_status_sex": [1, 2, 1, 2],
            "foreign_worker": [1, 1, 2, 2],
        }
    )
    target = pd.Series([0, 1, 0, 1])
    monkeypatch.setattr(
        data, "load_credit_dataset", lambda _=None: CreditDataset(features, target)
    )
    dataset = routing.credit_routing_dataset()
    assert dataset.threshold == 0.20
    assert dataset.features.shape == (4, 5)


def test_cli(tmp_path, monkeypatch) -> None:
    output, report = tmp_path / "o.json", tmp_path / "o.md"
    monkeypatch.setattr(
        routing,
        "run_routing_experiment",
        lambda **_: run_routing_experiment(
            repeats=2, resamples=10, datasets=[_small_dataset()], population_check=False
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["routing", "--output", str(output), "--report", str(report), "--no-figure"],
    )
    routing.main()
    assert output.exists() and report.exists()


def test_residual_error_rate_after_review() -> None:
    errors = np.array([True, True, False, False, False])
    score = np.array([0.9, 0.1, 0.8, 0.2, 0.3])
    rate = routing.residual_error_rate_after_review
    assert rate(errors, score, 0.4, 1.0, 0.0) == pytest.approx(1 / 5)
    assert rate(errors, score, 0.4, 0.5, 0.0) == pytest.approx(1.5 / 5)
    assert rate(errors, score, 0.4, 1.0, 1.0) == pytest.approx(2 / 5)


def test_repeat_interval() -> None:
    low, high = routing._repeat_interval([0.1, 0.2, 0.3])
    assert low < 0.2 < high
    assert routing._repeat_interval([0.1]) is None
    assert routing._fmt_interval([float("nan"), 1.0]) == "n/a"
    assert routing._fmt_interval([-0.1, 0.2]) == "[-0.100, +0.200]"


def test_learned_router_falls_back_with_few_errors() -> None:
    reference = {name: np.arange(10.0) for name in ("margin", "ood", "disagreement")}
    fallback = np.linspace(0, 1, 4)
    test = {name: np.full(4, 0.5) for name in reference}
    errors = np.zeros(10, dtype=bool)
    errors[:2] = True
    result = routing._learned_router(reference, errors, test, fallback=fallback)
    assert result is fallback
    errors[:6] = True
    learned = routing._learned_router(reference, errors, test, fallback=fallback)
    assert learned.shape == (4,) and learned is not fallback


def test_population_check_regenerates_data(monkeypatch) -> None:
    monkeypatch.setattr(
        routing,
        "offline_datasets",
        lambda random_state=0: [
            RoutingDataset(
                "synthetic_tiny",
                *make_classification(
                    n_samples=300, n_features=5, flip_y=0.1, random_state=random_state
                ),
                0.5,
                "t",
            )
        ],
    )
    rows = routing.regenerated_population_check(2)
    assert len(rows) == len(CONDITIONS)
    assert "repeat_ci95" in rows[0]["governance_composite"]


def test_report_marks_credit_addressed_when_included() -> None:
    payload = run_routing_experiment(
        repeats=2,
        resamples=10,
        datasets=[
            RoutingDataset(
                "south_german_credit", *_small_dataset().features_target(), 0.2, "c"
            )
        ],
        population_check=False,
    )
    assert "South German Credit is included in this run" in build_report(payload)


def test_zero_error_routing_writes_null_and_preserves_residual_risk(
    tmp_path, monkeypatch
) -> None:
    scores = {
        name: np.arange(20) for name in (*ROUTING_SCORES, *routing.EXPLORATORY_SCORES)
    }
    perfect = routing.RepeatOutcome(np.zeros(20, dtype=bool), scores, 1.0)
    monkeypatch.setattr(routing, "run_repeat", lambda *_args, **_kwargs: perfect)
    payload = run_routing_experiment(
        repeats=2, resamples=10, datasets=[_small_dataset()]
    )
    output, report, figure = (
        tmp_path / "routing.json",
        tmp_path / "routing.md",
        tmp_path / "routing.png",
    )
    write_outputs(payload, output, report, figure)
    for result in json.loads(output.read_text(encoding="utf-8"))["results"]:
        score = result["scores"]["confidence_only"]
        assert score["error_capture_20pct_mean"] is None
        assert score["automated_error_rate_20pct_mean"] == 0.0
        comp = result["comparisons_vs_confidence_only"]["governance_composite"]
        assert comp["error_capture_difference_ci95"] is None
        assert comp["aurc_difference_ci95"] == [0.0, 0.0]
        assert (
            result["exploratory_vs_confidence_only"]["learned_router"][
                "error_capture_difference_repeat_ci95"
            ]
            is None
        )
    assert "Error capture was unavailable in 3 cells." in report.read_text(
        encoding="utf-8"
    )
    assert figure.stat().st_size > 0


def test_paired_bootstrap_skips_zero_error_draws() -> None:
    errors = np.array([True] + [False] * 19)
    scores = {"good": -np.arange(20), "bad": np.arange(20)}
    outcome = routing.RepeatOutcome(errors, scores, 0.95)
    interval = routing._paired_bootstrap(
        [outcome], lambda e, s: error_capture(e, s, 0.2), "good", "bad", 50, 42
    )
    assert interval == [1.0, 1.0]
