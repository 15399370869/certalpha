import numpy as np
import pandas as pd

from certalpha.factor_search import pku_failure_adapter as adapter_module


class _FakeFold:
    def __init__(self):
        self.idx = pd.date_range("2020-01-01", periods=200, freq="B")
        self.mine_eval = np.arange(150)
        self.s1 = self.idx[self.mine_eval[-1]]
        self.y5 = pd.DataFrame(0.01, index=self.idx, columns=["a", "b", "c"])
        self.valid = pd.DataFrame(True, index=self.idx, columns=self.y5.columns)
        self.tradable = self.valid.copy()
        self.panel = pd.DataFrame(index=self.idx)

    def values(self, expression):
        return pd.DataFrame(1.0, index=self.idx, columns=self.y5.columns)


class _FakeEvaluator:
    def __init__(self):
        self.calls = []

    def evaluate(self, view, expression, direction, segment, want_daily=False):
        assert segment == "mine"
        self.calls.append((view.mine_eval[0], view.mine_eval[-1]))
        dates = view.idx[view.mine_eval]
        return {"ic_mean": 0.02, "icir": 0.3, "turnover": 0.2,
                "coverage": 0.9, "novelty": 0.4, "n_days": len(dates),
                "pos_month_share": 0.7, "worst_month_ic": 0.0,
                "state_consistency": 0.6,
                "ic_daily": {date: 0.02 for date in dates}}


def test_pku_adapter_uses_two_embargoed_mine_views(monkeypatch):
    monkeypatch.setattr(adapter_module, "build_probe_context", lambda *args: {})
    monkeypatch.setattr(adapter_module, "certify", lambda expr, probe: {"ok": True})
    fc, evaluator = _FakeFold(), _FakeEvaluator()
    adapter = adapter_module.PKUDevelopmentAdapter(
        fc, evaluator, data_hash="test", embargo_sessions=5)
    assert adapter.cheap_view.mine_eval[-1] + 5 < adapter.full_view.mine_eval[0]
    assert adapter.full_view.mine_eval[-1] <= fc.mine_eval[-1]
    legal = adapter.minimum_legality("close", {"direction": 1})
    assert all(legal[key] for key in ("time_valid", "data_valid", "mask_valid"))
    cheap = adapter.cheap_evaluate("close", {"direction": 1})
    full = adapter.full_evaluate("close", {"direction": 1})
    assert cheap["segment"] == "cheap_development"
    assert full["segment"] == "inner_development"
    assert full["metrics"]["decay_evidence"]["observed"] is True
    assert evaluator.calls == [(0, 89), (95, 149)]
