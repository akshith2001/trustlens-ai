import numpy as np
import pytest

from trustlens.calibration import expected_calibration_error


def test_perfectly_grouped_probabilities_have_zero_calibration_error() -> None:
    actual = np.array([0, 0, 1, 1])
    probabilities = np.array([0.0, 0.0, 1.0, 1.0])

    assert expected_calibration_error(actual, probabilities) == 0.0


def test_calibration_error_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        expected_calibration_error(np.array([0, 1]), np.array([0.1, np.nan]))
    with pytest.raises(ValueError, match="nonempty aligned"):
        expected_calibration_error(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="bins must be positive"):
        expected_calibration_error(np.array([0]), np.array([0.1]), bins=0)
