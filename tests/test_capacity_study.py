import json
import sys

import numpy as np
import pytest
from sklearn.datasets import make_classification

from trustlens import capacity_study as study
from trustlens.routing_experiment import RoutingDataset, run_repeat


def _dataset() -> RoutingDataset:
    features, target = make_classification(
        n_samples=500, n_features=6, n_informative=3, flip_y=0.1, random_state=2
    )
    return RoutingDataset("tiny", features, target, 0.5, "t")


def test_declared_datasets() -> None:
    names = [d.name for d in study.capacity_datasets()]
    assert names == [
        "synthetic_capacity_clusters",
        "synthetic_capacity_imbalanced",
        "digits_odd_vs_even",
    ]
    for dataset in study.capacity_datasets():
        assert set(np.unique(dataset.target)) == {0, 1}


@pytest.mark.parametrize("model", ["forest_depth_1", "forest_depth_full"])
def test_ladder_models_run(model: str) -> None:
    outcome = run_repeat(_dataset(), "in_distribution", 0, primary_model=model)
    assert outcome.errors.dtype == bool


def _cell(dataset, condition, model, gain, low, accuracy=0.8):
    return {
        "dataset": dataset,
        "condition": condition,
        "primary_model": model,
        "eligible": True,
        "primary_balanced_accuracy": accuracy,
        "learned_router": {"difference": gain, "ci95": [low, low + 0.1]},
    }


def test_decision_rules_confirm_and_reject() -> None:
    cells = []
    for dataset in ("a", "b", "c"):
        for condition in study.CONDITIONS:
            for rank, model in enumerate(study.LADDER):
                gain = 0.1 - 0.05 * rank
                cells.append(
                    _cell(
                        dataset,
                        condition,
                        model,
                        gain,
                        low=0.01 if rank == 0 else -0.2,
                        accuracy=0.6 + 0.08 * rank,
                    )
                )
    decisions = study.decide(cells)
    assert all(decisions[key]["confirmed"] for key in ("C1", "C2", "C3", "C4"))
    flipped = [
        dict(
            c,
            learned_router={
                "difference": -c["learned_router"]["difference"],
                "ci95": [0.05, 0.2],
            },
        )
        for c in cells
    ]
    decisions = study.decide(flipped)
    assert not decisions["C1"]["confirmed"]
    assert not decisions["C4"]["confirmed"]


def test_run_report_figure_and_cli(tmp_path, monkeypatch) -> None:
    payload = study.run_capacity_study(
        repeats=2, datasets=[_dataset()], models=(*study.LADDER, "logistic")
    )
    assert len(payload["cells"]) == 18
    payload["post_run_interpretation"] = ["Later."]
    report = study.build_report(payload)
    assert "Interpretation (written after the run)" in report
    figure = tmp_path / "f.png"
    study.write_figure(payload, figure)
    assert figure.stat().st_size > 0
    with pytest.raises(ValueError, match="repeats"):
        study.run_capacity_study(repeats=1)
    output, markdown = tmp_path / "o.json", tmp_path / "o.md"
    monkeypatch.setattr(study, "run_capacity_study", lambda **_: payload)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "c",
            "--output",
            str(output),
            "--report",
            str(markdown),
            "--figure",
            str(figure),
        ],
    )
    study.main()
    assert json.loads(output.read_text())["ladder"] == list(study.LADDER)
