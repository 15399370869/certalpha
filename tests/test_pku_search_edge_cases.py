import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from certalpha.factor_search.reward import gates_mine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pku_factor_evaluate as evaluate


@pytest.mark.parametrize("position", range(1, 7))
def test_search_gate_rejects_every_nonfinite_metric(position):
    args = [True, .8, 250, .02, .3, .2, .6]
    args[position] = np.nan
    passed, reasons = gates_mine(*args)
    assert not passed
    assert any(reason.endswith("_nonfinite") for reason in reasons)


def test_missing_top_sets_do_not_crash_incumbent_comparison(monkeypatch):
    ctx = object.__new__(evaluate.FoldContext)
    ctx._inc_sets_sel = None
    ctx.incumbents = [("close", 1)]
    ctx.q0 = pd.Timestamp("2020-01-01")
    ctx.q1 = pd.Timestamp("2020-01-02")
    ctx.trad_sel = pd.DataFrame([[True], [True]], index=[ctx.q0, ctx.q1])
    ctx.incumbent_values = lambda expr: pd.DataFrame([[1.], [2.]], index=[ctx.q0, ctx.q1])
    monkeypatch.setattr(evaluate, "daily_top_sets", lambda *a, **kw: ([None, {0}], None))
    assert ctx.incumbent_sets_sel() == [[frozenset(), frozenset({0})]]


def test_no_comparable_incumbents_are_insufficient_not_novel():
    dates = pd.bdate_range("2020-01-01", periods=12)
    cols = [f"S{i}" for i in range(40)]
    values = pd.DataFrame(np.tile(np.arange(40), (12, 1)), index=dates, columns=cols)
    ctx = object.__new__(evaluate.FoldContext)
    ctx.idx = dates
    ctx.close = values
    ctx.mine_mask2d = np.ones(values.shape, dtype=bool)
    ctx.y_mine = values
    ctx.s0, ctx.s1 = dates[0], dates[-1]
    ctx.trad_mine = values > -1
    ctx.values = lambda expr: values
    ctx.vol_ter = pd.Series("low", index=dates)
    ctx.incumbents = []
    result = evaluate.evaluate(ctx, "close", 1, "mine")
    assert result["n_comparable_incumbents"] == 0
    assert np.isnan(result["max_abs_corr_incumbent"])
    assert np.isnan(result["novelty"])
