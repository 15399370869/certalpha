import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from certalpha.temporal_fit import fit_available_pipeline, select_available_pipeline


def fixture():
    rng = np.random.default_rng(51)
    dates = pd.bdate_range("2022-01-01", periods=35)
    x = pd.DataFrame(rng.normal(size=(35, 4)), index=dates, columns=list("abcd"))
    x.iloc[2, 1] = np.nan
    y = x["a"] * 2 + rng.normal(size=35)
    times = pd.DataFrame({c: dates for c in x}, index=dates)
    maturity = pd.Series(dates + pd.offsets.BDay(5), index=dates)
    template = make_pipeline(SimpleImputer(), StandardScaler(), SelectKBest(f_regression, k=3),
                             PCA(n_components=2, svd_solver="full"), Ridge(alpha=1))
    return x, y, times, maturity, template


def test_full_and_cut_fit_same_entire_pipeline_and_exclude_unmatured_labels():
    x, y, times, maturity, template = fixture()
    t = x.index[22]
    a, lineage = fit_available_pipeline(template, x, y, times, maturity, fit_time=t)
    b, cut_lineage = fit_available_pipeline(template, x.loc[:t], y.loc[:t], times.loc[:t], maturity.loc[:t], fit_time=t)
    np.testing.assert_allclose(a.predict(x.iloc[:20]), b.predict(x.iloc[:20]), atol=1e-12)
    assert lineage["state_sha256"] == cut_lineage["state_sha256"]
    assert lineage["training_observation_ids"][-1] == str(x.index[17])
    assert not hasattr(template[-1], "coef_")


def test_future_features_and_targets_cannot_change_fit():
    x, y, times, maturity, template = fixture()
    t = x.index[22]
    a, first = fit_available_pipeline(template, x, y, times, maturity, fit_time=t)
    changed_x, changed_y = x.copy(), y.copy()
    changed_x.loc[x.index > t] = 1e9
    changed_y.loc[maturity > t] = -1e12
    b, second = fit_available_pipeline(template, changed_x, changed_y, times, maturity, fit_time=t)
    assert first["state_sha256"] == second["state_sha256"]


def test_no_fitted_transformers_are_reused():
    x, y, times, maturity, template = fixture()
    contaminated = template.fit(x.fillna(1000), y)
    _, a = fit_available_pipeline(contaminated, x, y, times, maturity, fit_time=x.index[22])
    _, b = fit_available_pipeline(fixture()[-1], x, y, times, maturity, fit_time=x.index[22])
    assert a["state_sha256"] == b["state_sha256"]


def test_missing_times_and_validation_overlap_fail_closed():
    x, y, times, maturity, template = fixture()
    with pytest.raises(ValueError, match="precede"):
        fit_available_pipeline(template, x, y, times, maturity, fit_time=x.index[20], validation_start=x.index[20])
    times[:] = pd.NaT
    with pytest.raises(ValueError, match="insufficient"):
        fit_available_pipeline(template, x, y, times, maturity, fit_time=x.index[20])


def selection_setup():
    x, y, times, maturity, template = fixture()
    folds = [{"train_ids": list(x.index[:15]), "validation_ids": list(x.index[15:18]),
              "fit_time": x.index[14]}]
    predictions = pd.Series(x.index, index=x.index)
    templates = {"ridge1": template, "ridge10": fixture()[-1].set_params(ridge__alpha=10)}
    return x, y, times, maturity, predictions, folds, templates


def test_selection_full_prefix_and_future_perturbation_are_identical():
    x, y, times, maturity, predictions, folds, templates = selection_setup()
    t = x.index[25]
    _, a = select_available_pipeline(templates, x, y, times, maturity, predictions, folds, decision_time=t)
    _, b = select_available_pipeline(templates, x.loc[:t], y.loc[:t], times.loc[:t],
                                      maturity.loc[:t], predictions.loc[:t], folds, decision_time=t)
    assert a["selected_model_id"] == b["selected_model_id"]
    assert a["mean_mse"] == b["mean_mse"]
    assert a["final_fit"]["state_sha256"] == b["final_fit"]["state_sha256"]
    y.loc[maturity > t] = 1e12
    _, c = select_available_pipeline(templates, x, y, times, maturity, predictions, folds, decision_time=t)
    assert a["final_fit"]["state_sha256"] == c["final_fit"]["state_sha256"]


def test_selection_cannot_consume_future_validation_labels():
    x, y, times, maturity, predictions, folds, templates = selection_setup()
    with pytest.raises(ValueError, match="not mature"):
        select_available_pipeline(templates, x, y, times, maturity, predictions, folds, decision_time=x.index[18])


def test_validation_features_cannot_arrive_after_prediction():
    x, y, times, maturity, predictions, folds, templates = selection_setup()
    times.loc[x.index[16], "a"] = x.index[25]
    with pytest.raises(ValueError, match="unavailable"):
        select_available_pipeline(templates, x, y, times, maturity, predictions, folds, decision_time=x.index[26])
