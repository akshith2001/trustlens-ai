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


def _small_dataset() -> RoutingDataset:
    features, target = make_classification(
        n_samples=400, n_features=6, n_informative=3, flip_y=0.1, random_state=0
    )
    return RoutingDataset(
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
    assert set(outcome.scores) == set(ROUTING_SCORES)
    assert all(len(v) == len(outcome.errors) for v in outcome.scores.values())
    budget = outcome.errors.mean()
    assert error_capture(outcome.errors, outcome.scores["oracle"], budget) == 1.0


def test_experiment_payload_report_and_figure(tmp_path) -> None:
    payload = run_routing_experiment(
        repeats=2, resamples=10, datasets=[_small_dataset()]
    )
    assert payload["schema_version"] == "1.0"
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
    assert "Limitations" in text and "confidence-only" in text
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
        data, "load_credit_dataset", lambda: CreditDataset(features, target)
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
            repeats=2, resamples=10, datasets=[_small_dataset()]
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["routing", "--output", str(output), "--report", str(report), "--no-figure"],
    )
    routing.main()
    assert output.exists() and report.exists()


def test_zero_error_routing_report_uses_null_capture(tmp_path, monkeypatch) -> None:
    scores = {name: np.arange(8) for name in ROUTING_SCORES}
    perfect = routing.RepeatOutcome(np.zeros(8, dtype=bool), scores, 1.0)
    monkeypatch.setattr(routing, "run_repeat", lambda *_: perfect)
    payload = run_routing_experiment(
        repeats=2, resamples=10, datasets=[_small_dataset()]
    )
    output = tmp_path / "routing.json"
    report = tmp_path / "routing.md"
    figure = tmp_path / "routing.png"
    write_outputs(payload, output, report, figure)

    persisted = json.loads(output.read_text(encoding="utf-8"))
    for result in persisted["results"]:
        score = result["scores"]["confidence_only"]
        assert score["error_capture_20pct_mean"] is None
        assert score["error_capture_20pct_sd"] is None
        assert score["automated_error_rate_20pct_mean"] == 0.0
        assert score["aurc_mean"] == 0.0
        comparison = result["comparisons_vs_confidence_only"]["governance_composite"]
        assert comparison["error_capture_difference"] is None
        assert comparison["error_capture_difference_ci95"] is None
        assert comparison["aurc_difference_ci95"] == [0.0, 0.0]
    assert "Error capture was unavailable in 3 cells." in report.read_text(
        encoding="utf-8"
    )
    assert figure.stat().st_size > 0


def test_sparse_error_bootstrap_ignores_draws_without_errors() -> None:
    errors = np.array([True] + [False] * 19)
    scores = {
        name: np.arange(len(errors))
        if name == "confidence_only"
        else -np.arange(len(errors))
        for name in ROUTING_SCORES
    }
    result = routing.summarise([routing.RepeatOutcome(errors, scores, 0.95)], 50, 42)
    comparison = result["comparisons_vs_confidence_only"]["governance_composite"]
    assert comparison["error_capture_difference"] == 1.0
    assert comparison["error_capture_difference_ci95"] == [1.0, 1.0]
