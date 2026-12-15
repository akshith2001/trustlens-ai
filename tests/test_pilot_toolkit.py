import csv
import json
import sys
from pathlib import Path

import pytest

from trustlens import pilot_toolkit as toolkit
from trustlens.human_factors import load_vignettes

DATA = Path("data/pilot_vignettes.json")


def _vignettes():
    return load_vignettes(DATA)


def _ids():
    return {v.vignette_id for v in _vignettes()}


def test_survey_is_offline_and_hides_scoring_key() -> None:
    page = toolkit.build_survey_html(_vignettes())
    assert page.startswith("<!DOCTYPE html>")
    assert "http://" not in page and "https://" not in page
    assert "fetch(" not in page and "XMLHttpRequest" not in page
    arms = json.loads(page.split("const DATA = ", 1)[1].split(";\n", 1)[0])["arms"]
    for case in arms["contract"]:
        assert "required_action" not in case["evidence_contract"]
        assert "expected_action" not in case
    assert "explanation" not in arms["score"][0]


def test_simulated_pipeline_is_labelled(tmp_path) -> None:
    path = tmp_path / "sim.csv"
    toolkit.write_csv(toolkit.simulate_responses(_vignettes(), 3), path)
    responses = toolkit.read_responses([path], _ids())
    result = toolkit.analyse(responses, _vignettes())
    assert result["status"] == "simulated_demonstration"
    assert result["participants"] == 9
    assert set(result["comparisons"]) == {"contract_vs_score", "contract_vs_explain"}
    report = toolkit.build_analysis_report(result)
    assert "SIMULATED DEMONSTRATION" in report
    assert "SIM-" not in report


def test_real_codes_are_not_labelled_simulated(tmp_path) -> None:
    rows = toolkit.simulate_responses(_vignettes(), 1)
    for row in rows:
        row["participant_code"] = row["participant_code"].replace("SIM-", "P-")
    path = tmp_path / "real.csv"
    toolkit.write_csv(rows, path)
    result = toolkit.analyse(toolkit.read_responses([path], _ids()), _vignettes())
    assert result["status"] == "pilot_responses"
    assert result["comparisons"] == {}
    assert "SIMULATED" not in toolkit.build_analysis_report(result)


def _write(path: Path, rows: list[dict[str, str]], fields=toolkit.RESPONSE_FIELDS):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"arm": "bogus"}, "unknown arm"),
        ({"vignette_id": "Z99"}, "unknown vignette"),
        ({"selected_action": "approve"}, "unknown action"),
        ({"confidence": "9"}, "confidence"),
        ({"participant_code": " "}, "participant code"),
        ({"seconds": "nan"}, "seconds"),
        ({"seconds": "-1"}, "seconds"),
    ],
)
def test_invalid_rows_are_rejected(tmp_path, change, message) -> None:
    row = toolkit.simulate_responses(_vignettes(), 1)[0] | change
    path = tmp_path / "bad.csv"
    _write(path, [row])
    with pytest.raises(ValueError, match=message):
        toolkit.read_responses([path], _ids())


def test_duplicates_columns_and_arm_switching_are_rejected(tmp_path) -> None:
    row = toolkit.simulate_responses(_vignettes(), 1)[0]
    path = tmp_path / "dup.csv"
    _write(path, [row, row])
    with pytest.raises(ValueError, match="duplicate"):
        toolkit.read_responses([path], _ids())
    _write(path, [{"a": 1}], fields=("a",))
    with pytest.raises(ValueError, match="columns"):
        toolkit.read_responses([path], _ids())
    other = dict(row, arm="score" if row["arm"] != "score" else "explain")
    other["vignette_id"] = next(i for i in _ids() if i != row["vignette_id"])
    _write(path, [row, other])
    with pytest.raises(ValueError, match="more than one arm"):
        toolkit.read_responses([path], _ids())


def test_permutation_p_value_exact_and_monte_carlo() -> None:
    assert toolkit._permutation_p_value([1.0, 1.0], [0.0, 0.0]) == pytest.approx(2 / 6)
    assert toolkit._permutation_p_value([0.5] * 3, [0.5] * 3) == 1.0
    p_value = toolkit._permutation_p_value([1.0] * 12, [0.0] * 12, limit=200)
    assert 0 < p_value < 0.05


def test_empty_arm_report() -> None:
    result = {
        "status": "pilot_responses",
        "participants": 0,
        "arms": {"score": {"participants": 0}},
        "comparisons": {},
        "notes": ["n"],
    }
    assert "| score | 0 | 0 |" in toolkit.build_analysis_report(result)


def test_clis(tmp_path, monkeypatch) -> None:
    survey = tmp_path / "survey.html"
    monkeypatch.setattr(sys, "argv", ["s", "--output", str(survey)])
    toolkit.survey_main()
    assert survey.exists()
    report, payload = tmp_path / "a.md", tmp_path / "a.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["a", "--simulate", "2", "--report", str(report), "--json", str(payload)],
    )
    toolkit.analysis_main()
    assert json.loads(payload.read_text())["status"] == "simulated_demonstration"
    monkeypatch.setattr(sys, "argv", ["a", "--report", str(report)])
    with pytest.raises(SystemExit):
        toolkit.analysis_main()
