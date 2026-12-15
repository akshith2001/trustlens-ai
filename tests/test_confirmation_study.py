import json
import sys

import numpy as np
import pytest
from sklearn.datasets import make_classification

from trustlens import confirmation_study as study
from trustlens.routing_experiment import RepeatOutcome, RoutingDataset, run_repeat


def _dataset() -> RoutingDataset:
    features, target = make_classification(
        n_samples=500, n_features=6, n_informative=3, flip_y=0.1, random_state=1
    )
    return RoutingDataset("tiny", features, target, 0.5, "t")


def test_declared_datasets_are_unseen_and_binary() -> None:
    datasets = study.confirmation_datasets()
    assert [d.name for d in datasets] == [
        "synthetic_confirm_imbalanced",
        "synthetic_confirm_nonlinear",
        "digits_odd_vs_even",
    ]
    for dataset in datasets:
        assert set(np.unique(dataset.target)) == {0, 1}


@pytest.mark.parametrize(
    "model", ["calibrated_forest", "logistic", "uncalibrated_boosting"]
)
def test_primary_models_run(model: str) -> None:
    outcome = run_repeat(_dataset(), "in_distribution", 0, primary_model=model)
    assert len(outcome.errors) == len(outcome.scores["confidence_only"])


def test_unknown_primary_model() -> None:
    with pytest.raises(ValueError, match="unknown primary model"):
        run_repeat(_dataset(), "in_distribution", 0, primary_model="svm")


def _cell(model: str, composite: str, gate: str, learned: str, eligible=True):
    return {
        "primary_model": model,
        "eligible": eligible,
        "governance_composite": {"verdict": composite},
        "ood_gate_then_confidence": {"verdict": gate},
        "learned_router": {"verdict": learned},
    }


def test_decision_rules() -> None:
    models = ("calibrated_forest", "logistic", "uncalibrated_boosting")
    cells = [_cell(m, "worse", "worse", "no clear difference") for m in models]
    cells.append(_cell("logistic", "better", "better", "better", eligible=False))
    decisions = study.decide(cells)
    assert all(decisions[key]["confirmed"] for key in ("H1", "H2", "H3", "H4"))
    cells[1] = _cell("logistic", "better", "worse", "better")
    decisions = study.decide(cells)
    assert not decisions["H1"]["confirmed"]
    assert not decisions["H3"]["confirmed"]
    assert not decisions["H4"]["confirmed"]
    assert decisions["H2"]["confirmed"]


def test_verdict_helper() -> None:
    assert study._verdict([0.1, 0.2]) == "better"
    assert study._verdict([-0.2, -0.1]) == "worse"
    assert study._verdict([-0.1, 0.1]) == "no clear difference"
    assert study._verdict(None) == "unavailable"


def test_study_report_and_cli(tmp_path, monkeypatch) -> None:
    payload = study.run_confirmation_study(
        repeats=2, datasets=[_dataset()], models=("logistic",)
    )
    assert len(payload["cells"]) == 3
    payload["post_run_interpretation"] = ["Written later."]
    report = study.build_report(payload)
    assert "Interpretation (written after the run)" in report
    assert "Deviations from the preregistration" in report
    with pytest.raises(ValueError, match="repeats"):
        study.run_confirmation_study(repeats=1)

    output, markdown = tmp_path / "c.json", tmp_path / "c.md"
    monkeypatch.setattr(study, "run_confirmation_study", lambda **_: payload)
    monkeypatch.setattr(
        sys, "argv", ["c", "--output", str(output), "--report", str(markdown)]
    )
    study.main()
    assert json.loads(output.read_text())["schema_version"] == "1.0"


def test_zero_error_confirmation_is_ineligible_and_serializable(monkeypatch) -> None:
    score_names = ("confidence_only", *study.CHALLENGERS)
    perfect = RepeatOutcome(
        np.zeros(20, dtype=bool), {name: np.arange(20) for name in score_names}, 1.0
    )
    monkeypatch.setattr(study, "run_repeat", lambda *_args, **_kwargs: perfect)
    dataset = study.confirmation_datasets()[0]
    payload = study.run_confirmation_study(repeats=2, datasets=[dataset])
    cell = payload["cells"][0]
    assert cell["eligible"] is False
    assert cell["confidence_capture"] is None
    assert cell["governance_composite"]["ci95"] is None
    assert cell["governance_composite"]["verdict"] == "unavailable"
    assert all(not entry["confirmed"] for entry in payload["decisions"].values())
    assert "n/a" in study.build_report(payload)
    json.dumps(payload, allow_nan=False)
