from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.replay_tsfresh_frozen_model import _compare, _predict


def test_replay_stage_rejects_missingness_drift():
    left = pd.DataFrame({"a": [1.0, np.nan]})
    right = pd.DataFrame({"a": [1.0, 0.0]})
    with pytest.raises(RuntimeError, match="missing-value pattern"):
        _compare(left, right, name="test")


def test_frozen_linear_predictor_binds_feature_order():
    x = pd.DataFrame({"b": [1.0], "a": [2.0]})
    model = {"name": "frozen", "feature_names": ["a", "b"],
             "coefficients": [3.0, 5.0], "intercept": -1.0}
    assert _predict(model, x).iloc[0] == 10.0


@pytest.mark.parametrize("left,right", [(np.inf, -np.inf), (-np.inf, np.inf),
                                        (1.0, np.inf), (np.inf, 1.0), (1.0, -np.inf)])
def test_replay_rejects_infinity_sign_or_finiteness_drift(left, right):
    with pytest.raises(RuntimeError, match="infinite-value pattern"):
        _compare(pd.DataFrame({"x": [left]}), pd.DataFrame({"x": [right]}), name="test")


def test_replay_accepts_identical_nan_and_signed_infinity_patterns():
    values = pd.DataFrame({"x": [np.inf, -np.inf, np.nan, 1.0], "missing": [np.nan] * 4})
    assert _compare(values, values.copy(), name="test")["max_abs_difference"] == 0.0


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_frozen_predictor_rejects_every_nonfinite_feature(value):
    model = {"name": "frozen", "feature_names": ["a"], "coefficients": [1.], "intercept": 0.}
    with pytest.raises(RuntimeError, match="non-finite"):
        _predict(model, pd.DataFrame({"a": [value]}))


def test_frozen_preprocessing_uses_registered_median_for_nonfinite_inputs():
    from scripts.replay_tsfresh_frozen_model import _transform_with_parameters
    params = pd.DataFrame({"median": [4.], "mean": [2.], "std": [2.]}, index=["a"])
    actual = _transform_with_parameters(pd.DataFrame({"a": [np.nan, np.inf, -np.inf]}), params)
    assert actual["a"].tolist() == [1., 1., 1.]


def test_frozen_predictor_rejects_overflowing_predictions():
    model = {"name": "frozen", "feature_names": ["a"], "coefficients": [1e308], "intercept": 0.}
    with pytest.raises(RuntimeError, match="predictions contain non-finite"):
        _predict(model, pd.DataFrame({"a": [1e308]}))
