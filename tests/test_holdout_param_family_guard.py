"""Sealed-family regression: synthetic inputs only, no production seals/trial writes."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from certalpha import holdout as hd
from certalpha import manifests as mf
from certalpha import orchestrator as om
from certalpha import param_family as pf
from certalpha.spec import FactorSpec, LabelSpec


def _spec():
    return FactorSpec("guard_case", "test hypothesis", "test rationale",
                      "rank(close / delay(close, 10) - 1)",
                      params={"window": 10}, label=LabelSpec(horizon=5, purge=5))


def _bare_orch():
    obj = object.__new__(om.Orchestrator)
    obj.cfg = om.OrchestratorConfig(holdout_start="2022-01-01")
    return obj


@pytest.mark.parametrize("train_only", [False, True])
def test_external_family_rejected_before_any_process_work(train_only):
    # A cropped external result is still untrusted: generation may have seen holdout.
    dates = pd.bdate_range("2021-12-01", periods=40)
    if train_only:
        dates = dates[dates < "2022-01-01"]
    family = pd.DataFrame({"a": 1.0, "b": -1.0}, index=dates)
    # _done_ids and ledger are deliberately absent; the guard must run first.
    with pytest.raises(ValueError, match="forbids external param_family_returns"):
        _bare_orch().process(_spec(), None, None, param_family_returns=family)


def test_external_callback_rejected_before_agent_or_callback_runs():
    calls = []
    def callback(spec):
        calls.append(spec)
        raise AssertionError("must not evaluate an external callback")
    with pytest.raises(ValueError, match="forbids external param_family_fn"):
        _bare_orch().run_agent_loop(None, None, None, param_family_fn=callback)
    assert calls == []


@pytest.mark.parametrize("misalignment", ["shifted", "reversed", "non_datetime"])
def test_sealed_input_date_axes_fail_before_compile(misalignment):
    dates = pd.bdate_range("2021-12-01", periods=40)
    p = pd.DataFrame({"x": 1.0}, index=dates)
    labels = p.copy()
    if misalignment == "shifted":
        labels.index = dates + pd.Timedelta(days=1)
    elif misalignment == "reversed":
        labels = labels.iloc[::-1]
    else:
        labels.index = range(len(labels))
    with pytest.raises(ValueError, match="identical panel/label dates"):
        _bare_orch().process(_spec(), p, labels)


def test_workspace_defers_family_to_orchestrator():
    path = Path(__file__).resolve().parents[1] / "scripts" / "_ws_run_factor.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert not any(isinstance(n.func, ast.Name) and
                   n.func.id == "build_param_family_returns" for n in calls)
    process_calls = [n for n in calls if isinstance(n.func, ast.Attribute)
                     and n.func.attr == "process"]
    assert process_calls
    for call in process_calls:
        for kw in call.keywords:
            if kw.arg == "param_family_returns":
                assert isinstance(kw.value, ast.Constant) and kw.value.value is None


@pytest.mark.parametrize("bad_axis", ["descending", "duplicate", "nat"])
def test_split_rejects_ambiguous_date_axis(bad_axis):
    dates = pd.bdate_range("2021-01-01", periods=30)
    if bad_axis == "descending":
        dates = dates[::-1]
    elif bad_axis == "duplicate":
        dates = dates.insert(2, dates[1])
    else:
        dates = dates.insert(2, pd.NaT)
    with pytest.raises(ValueError, match="valid, unique and increasing"):
        hd.split_dates(dates, holdout_start="2021-01-20", embargo=5)


@pytest.mark.parametrize("embargo", [10, 11])
def test_short_train_cannot_silently_disable_embargo(embargo):
    dates = pd.bdate_range("2021-01-01", periods=20)
    with pytest.raises(ValueError, match="too short"):
        hd.split_dates(dates, holdout_start=str(dates[10].date()), embargo=embargo)


@pytest.mark.parametrize("embargo", [-1, 0.5, True])
def test_invalid_embargo_rejected(embargo):
    with pytest.raises(ValueError, match="nonnegative integer"):
        hd.split_dates(pd.bdate_range("2021-01-01", periods=40),
                       holdout_start="2021-02-01", embargo=embargo)


def test_family_output_cannot_contain_excluded_dates():
    dates = pd.bdate_range("2021-01-01", periods=40)
    family = pd.DataFrame({"a": 1.0, "b": 0.0}, index=dates)
    with pytest.raises(ValueError, match="outside train_eval"):
        pf.validate_param_family_dates(family, dates[:-10])
    pf.validate_param_family_dates(family.iloc[:-10], dates[:-10])


@pytest.mark.parametrize("kind", ["duplicate", "reversed", "nat", "empty", "integer"])
def test_invalid_family_output_axis_fails_closed(kind):
    dates = pd.bdate_range("2021-01-01", periods=40)
    family = pd.DataFrame({"a": 1.0, "b": 0.0}, index=dates)
    if kind == "duplicate":
        family = pd.concat([family, family.iloc[-1:]])
    elif kind == "reversed":
        family = family.iloc[::-1]
    elif kind == "nat":
        family.index = dates[:-1].append(pd.DatetimeIndex([pd.NaT]))
    elif kind == "empty":
        family = family.iloc[:0]
    else:
        family.index = range(len(family))
    with pytest.raises(ValueError):
        pf.validate_param_family_dates(family, dates)


class _StopBeforeFullcheck(Exception):
    pass


def _capture_training_family(monkeypatch, tmp_path, mutate_sealed):
    dates = pd.bdate_range("2021-01-01", periods=220)
    cols = [f"s{i:02}" for i in range(20)]
    rng = np.random.default_rng(1729)
    close = pd.DataFrame(100 * np.exp(np.cumsum(
        rng.normal(0, 0.01, (len(dates), len(cols))), axis=0)), index=dates, columns=cols)
    cut = dates[170]
    if mutate_sealed:
        close.loc[cut:] = rng.uniform(1, 100000, (len(dates[170:]), len(cols)))
    panel = pd.concat({"close": close, "open": close * 1.001}, axis=1)
    # Next-open horizon: labels near cutoff change, and must be removed by embargo.
    fwd = panel["open"].shift(-6) / panel["open"].shift(-1) - 1
    cfg = om.OrchestratorConfig(workdir=str(tmp_path / str(mutate_sealed)),
        holdout_start=str(cut.date()), use_global_trial_ledger=False, spec_grid=False)
    monkeypatch.setattr(mf, "code_manifest_hash", lambda: "test-code")
    monkeypatch.setattr(mf, "data_manifest_hash", lambda _: "test-data")
    monkeypatch.setattr(mf, "write_config_snapshot", lambda *a, **k: None)
    monkeypatch.setattr(mf, "append_seed_ledger", lambda *a, **k: None)
    # No production seal or trial registry calls are permitted by this test.
    monkeypatch.setattr(hd, "read_frozen_shortlist_hash", lambda _: "test-frozen")
    monkeypatch.setattr(hd, "seal_path_for", lambda *a, **k: str(tmp_path / "absent.json"))
    monkeypatch.setattr(hd, "ensure_seal", lambda *a, **k: None)
    monkeypatch.setattr(om, "prescreen", lambda *a, **k: SimpleNamespace(
        passed=True, mean_rankic=0.1, icir=1.0, coverage=1.0, icir_valid=False))
    # Gate result is a stub to reach the family stage, not evidence of factor validity.
    captured = {}
    builder = pf.build_param_family_returns
    def spy(spec, p, f):
        captured["panel_dates"] = p.index.copy()
        captured["label_dates"] = f.index.copy()
        assert p.index.max() < cut and f.index.max() < cut
        return builder(spec, p, f)
    monkeypatch.setattr(pf, "build_param_family_returns", spy)
    def fullcheck(factor, labels, **kw):
        captured["family"] = kw["param_family_returns"]
        captured["labels"] = labels.copy()
        raise _StopBeforeFullcheck
    monkeypatch.setattr(om, "full_check", fullcheck)
    with pytest.raises(_StopBeforeFullcheck):
        om.Orchestrator(cfg).process(_spec(), panel, fwd)
    expected = dates[:160]  # 170 pre-cut rows minus horizon(5)+purge(5).
    pd.testing.assert_index_equal(captured["panel_dates"], expected)
    pd.testing.assert_index_equal(captured["label_dates"], expected)
    assert captured["family"] is not None and captured["family"].shape[1] >= 2
    pf.validate_param_family_dates(captured["family"], expected)
    return captured


def test_sealed_market_and_label_mutation_cannot_change_training_family(monkeypatch, tmp_path):
    with monkeypatch.context() as m:
        before = _capture_training_family(m, tmp_path, False)
    with monkeypatch.context() as m:
        after = _capture_training_family(m, tmp_path, True)
    pd.testing.assert_frame_equal(before["family"], after["family"], check_exact=True)
    pd.testing.assert_frame_equal(before["labels"], after["labels"], check_exact=True)


def test_internal_builder_injecting_sealed_dates_is_rejected(monkeypatch, tmp_path):
    def unsafe_builder(spec, panel, labels):
        bad_dates = panel.index.append(pd.DatetimeIndex([pd.Timestamp("2022-01-01")]))
        return pd.DataFrame({"a": 0.1, "b": 0.2}, index=bad_dates)
    monkeypatch.setattr(pf, "build_param_family_returns", unsafe_builder)
    with pytest.raises(ValueError, match="outside train_eval"):
        _capture_training_family(monkeypatch, tmp_path, False)


def test_sealed_protocol_identity_changes_without_rewriting_legacy():
    cfg = om.OrchestratorConfig(holdout_start="2022-01-01")
    assert om.protocol_hash(cfg) != om.protocol_hash(om.OrchestratorConfig())
    source = Path(om.__file__).read_text(encoding="utf-8")
    assert 'proto["holdout_param_family_policy"] = "internal_train_eval_v2"' in source


if __name__ == "__main__":
    # run_all 直跑入口: pytest 执行 + 末行 JSON 汇总 {passed,total,status}
    import json as _json
    import sys as _sys

    import pytest as _pytest

    class _Counter:
        def __init__(self):
            self.total = 0
            self.passed = 0

        def pytest_collection_finish(self, session):
            self.total = len(session.items)

        def pytest_runtest_logreport(self, report):
            if report.when == "call" and report.passed:
                self.passed += 1

    _c = _Counter()
    _rc = _pytest.main(
        [__file__, "-q", "--no-header", "-p", "no:cacheprovider"],
        plugins=[_c],
    )
    _ok = int(_rc) == 0 and _c.total > 0 and _c.passed == _c.total
    print(_json.dumps({"passed": _c.passed, "total": _c.total,
                       "status": "pass" if _ok else "fail"}))
    _sys.exit(0 if _ok else 1)

