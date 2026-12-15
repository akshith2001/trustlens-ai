import json
import sys

import numpy as np
import pytest
from sklearn.datasets import make_classification

from trustlens import generalisation_study as study
from trustlens import routing_experiment as routing
from trustlens.routing_experiment import RoutingDataset, run_repeat


def _dataset(seed: int = 3) -> RoutingDataset:
    features, target = make_classification(
        n_samples=500, n_features=6, n_informative=3, flip_y=0.1, random_state=seed
    )
    return RoutingDataset("tiny", features, target, 0.5, "t")


def test_declared_datasets() -> None:
    names = [d.name for d in study.generalisation_datasets()]
    assert names == ["synthetic_general_a", "synthetic_general_b", "digits_low_vs_high"]
    for dataset in study.generalisation_datasets():
        assert set(np.unique(dataset.target)) == {0, 1}


@pytest.mark.parametrize("rung", [1, 5])
def test_boosting_ladder_and_new_outcome_fields(rung: int) -> None:
    outcome = run_repeat(
        _dataset(), "in_distribution", 0, primary_model=f"boosting_capacity_{rung}"
    )
    assert np.isfinite(outcome.primary_misfit)
    assert outcome.adaptive_choice in {"confidence_only", "learned_router"}
    assert "adaptive_router" in outcome.scores


def test_adaptive_router_uses_calibration_only() -> None:
    generator = np.random.default_rng(0)
    n = 400
    signal = generator.random(n)
    errors = signal > 0.8
    reference = {
        "margin": generator.random(n),
        "ood": signal + generator.normal(0, 0.01, n),
        "disagreement": generator.random(n),
    }
    assert routing.choose_adaptive_router(reference, errors, 0) == "learned_router"
    reference["margin"] = signal
    reference["ood"] = generator.random(n)
    assert routing.choose_adaptive_router(reference, errors, 0) == "confidence_only"
    few = np.zeros(n, dtype=bool)
    few[:3] = True
    assert routing.choose_adaptive_router(reference, few, 0) == "confidence_only"


def _cell(dataset, condition, model, gain, misfit, adaptive="no clear difference"):
    return {
        "dataset": dataset,
        "condition": condition,
        "primary_model": model,
        "eligible": True,
        "misfit_gap": misfit,
        "learned_router": {"gain": gain},
        "adaptive_router": {"verdict": adaptive},
    }


def test_decision_rules() -> None:
    cells = []
    for dataset in ("a", "b", "c"):
        for condition in study.CONDITIONS:
            for rung, model in enumerate(study.LADDER):
                cells.append(
                    _cell(
                        dataset,
                        condition,
                        model,
                        gain=0.1 - 0.04 * rung,
                        misfit=0.05 - 0.01 * rung,
                        adaptive="better" if rung < 2 else "no clear difference",
                    )
                )
    decisions = study.decide(cells)
    assert all(decisions[k]["confirmed"] for k in ("G1", "G2", "G3", "G4"))
    for cell in cells:
        cell["adaptive_router"]["verdict"] = "worse"
    decisions = study.decide(cells)
    assert not decisions["G3"]["confirmed"] and not decisions["G4"]["confirmed"]


def test_credit_decision_rule() -> None:
    cells = [
        _cell("fico", condition, model, gain, 0.0)
        for condition in study.CREDIT_CONDITIONS
        for model, gain in (("forest_depth_1", 0.05), ("forest_depth_full", -0.01))
    ]
    assert study.decide_credit(cells)["G5"]["confirmed"]
    cells[0]["adaptive_router"]["verdict"] = "worse"
    assert not study.decide_credit(cells)["G5"]["confirmed"]


def test_runs_reports_and_cli(tmp_path, monkeypatch) -> None:
    payload = study.run_generalisation_study(
        repeats=2, datasets=[_dataset()], models=("boosting_capacity_1", "logistic")
    )
    assert len(payload["cells"]) == 6
    payload["post_run_interpretation"] = ["Later."]
    report = study.build_report(payload, "T")
    assert "Interpretation (written after the run)" in report and "G4" in report
    with pytest.raises(ValueError, match="repeats"):
        study.run_generalisation_study(repeats=1)

    credit = study.run_credit_study(repeats=2, dataset=_dataset(4))
    assert "G5" in study.build_report(credit, "C")

    monkeypatch.setattr(study, "run_generalisation_study", lambda **_: payload)
    monkeypatch.setattr(study, "run_credit_study", lambda **_: credit)
    for flag, key in (([], "G1"), (["--credit"], "G5")):
        output, markdown = tmp_path / f"{key}.json", tmp_path / f"{key}.md"
        monkeypatch.setattr(
            sys,
            "argv",
            ["g", *flag, "--output", str(output), "--report", str(markdown)],
        )
        study.main()
        assert key in json.loads(output.read_text())["decisions"]


def test_heloc_loader_imputes(monkeypatch) -> None:
    import pandas as pd

    from trustlens import external_validation

    frame = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan, 2.0, 2.0]})
    monkeypatch.setattr(
        external_validation,
        "load_heloc_reference",
        lambda: (frame, np.array([0, 1, 0])),
    )
    dataset = study.heloc_routing_dataset()
    assert not np.isnan(dataset.features).any()
    assert dataset.features[1, 0] == 2.0


def test_zero_error_cell_marks_capture_and_comparisons_unavailable(monkeypatch) -> None:
    perfect = routing.RepeatOutcome(
        np.zeros(20, dtype=bool),
        {name: np.arange(20) for name in ("confidence_only", *study.ROUTERS)},
        1.0,
        primary_misfit=0.0,
    )
    monkeypatch.setattr(study, "run_repeat", lambda *_args, **_kwargs: perfect)
    cell = study.evaluate_cell(_dataset(), "in_distribution", study.LADDER[0], 2)
    assert cell["eligible"] is False
    assert cell["confidence_capture"] is None
    assert cell["adaptive_router"] == {
        "gain": None,
        "ci95": None,
        "verdict": "unavailable",
    }
    json.dumps(cell, allow_nan=False)
