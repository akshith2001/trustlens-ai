import numpy as np
import pandas as pd
import pytest

from trustlens import drift
from trustlens.drift import drift_action


def test_drift_policy_pauses_at_threshold() -> None:
    assert drift_action(0.69) == "continue_monitoring"
    assert drift_action(0.70) == "pause_and_investigate"


def test_drift_small_samples_keep_both_classes_in_each_fold(monkeypatch) -> None:
    def check_folds(_detector, _features, source, *, cv, scoring):
        assert scoring == "roc_auc"
        splits = list(cv.split(_features, source))
        assert len(splits) == 3
        assert all(set(source[held_out]) == {0, 1} for _, held_out in splits)
        return np.array([0.5, 0.6, 0.7])

    monkeypatch.setattr(drift, "cross_val_score", check_folds)
    frame = pd.DataFrame({"x": [1, 2, 3]})
    assert drift.detect_covariate_drift(
        frame, frame
    ).adversarial_auc_mean == pytest.approx(0.6)
    with pytest.raises(ValueError, match="at least two records"):
        drift.detect_covariate_drift(frame.iloc[:1], frame)
