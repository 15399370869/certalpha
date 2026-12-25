"""The same selection order must imply the same evidence, including negative signs."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from certalpha.factor_window import selection_sign
from certalpha.intent_probe import inspect_factor
from certalpha.orchestrator import Orchestrator, OrchestratorConfig, compile_expression
from certalpha.paired_evidence import compare, replay_branch, save_panel
from certalpha.prescreen import daily_rank_ic
from certalpha.spec import FactorSpec


LOW = "rank(close/delay(close,20)-1)"
HIGH = "rank(delay(close,20)/close)"


def sample():
    rng = np.random.default_rng(22)
    dates = pd.bdate_range("2022-01-03", periods=120)
    close = pd.DataFrame(rng.uniform(10, 60, (120, 60)), index=dates)
    p = pd.concat(dict(close=close, universe_member=close.notna()), axis=1)
    y = (close.shift(20)/close).rank(axis=1, pct=True) + rng.normal(0, .5, close.shape)
    return p, y


@pytest.mark.parametrize("invalid", [True, False, 0, 2, "-1", None])
def test_invalid_sign_fails_before_prescreen(invalid):
    result = inspect_factor(dict(expression="rank(volume)", params={"direction": invalid}))
    assert result["direction"] == "fail" and not result["allowed"]
    assert selection_sign({}) == 1


def test_top_level_direction_matches_worker_and_conflicts_are_rejected():
    factor = dict(name="20日反转", expression=LOW, direction=-1)
    assert inspect_factor(factor)["allowed"]
    assert not inspect_factor(dict(factor, params=dict(direction=1)))["allowed"]


def test_orchestrator_gate_grid_and_inference(tmp_path):
    panel, labels = sample()
    stages = []
    for i, (expr, sign) in enumerate(((LOW, -1), (HIGH, 1), (LOW, 1))):
        spec = FactorSpec(f"test_{i}", "20日反转", "近期跌幅大的股票优先",
                          expr, params=dict(direction=sign, window=20))
        cfg = OrchestratorConfig(workdir=str(tmp_path / str(i)), use_global_trial_ledger=False)
        result = Orchestrator(cfg).process(spec, panel, labels)
        stages.append(result["stages"])
    a, b, wrong = [r["prescreen"] for r in stages]
    assert a["passed"] and b["passed"] and not wrong["passed"]
    assert a["raw_rankic"] == -a["mean_rankic"] == wrong["mean_rankic"]
    assert a["mean_rankic"] == b["mean_rankic"] == .50024
    assert a["icir"] == b["icir"] == 5.1711
    assert a["group_means"] == b["group_means"]
    assert a["turnover"] == b["turnover"]
    for r in stages[:2]:
        assert r["spec_grid"]["base"]["mean_rankic"] == a["mean_rankic"]
        assert r["statistical_report"]["ic"]["mean"] == pytest.approx(.50024, abs=5e-6)


def test_v1_raw_archives_and_replay_use_selected_direction(tmp_path, monkeypatch):
    from certalpha.branch_memory import window_edit
    from certalpha import portfolio_execution

    panel, labels = sample()
    design = dict(direction=-1, trading_design={"label_horizon_days": 5})
    rows, raw = [], []
    for name, expr in (("parent", LOW), ("child", LOW.replace("20", "16"))):
        spec = FactorSpec(name, "反转", "跌幅大的优先", expr, params=design)
        x = compile_expression(spec, panel)(panel).dropna(how="all")
        raw.append(x)
        folder = tmp_path / name
        folder.mkdir()
        rows.append(dict(run_id=name, design=design, expression=expr,
                         panel=save_panel(folder, x, labels.loc[x.index], None)))
    pair = compare(tmp_path, *rows)
    expected = [daily_rank_ic(-x.iloc[-100:], labels.iloc[-100:]).mean() for x in raw]
    assert pair["rankic"] == pytest.approx(expected)
    assert pair["rankic_delta"] == pytest.approx(expected[1] - expected[0])
    plan = dict(baseline=rows[0], parent_id="parent", expression=spec.expression,
                edit=window_edit(LOW, spec.expression))
    execute = Mock(return_value={"status": "INSUFFICIENT_EXECUTION_EVIDENCE"})
    monkeypatch.setattr(portfolio_execution, "safe_portfolio_execution", execute)
    replay = replay_branch(plan, spec, panel, labels, raw[1], [])
    assert replay["rankic"] == pytest.approx(expected)
    pd.testing.assert_frame_equal(execute.call_args.args[0], -raw[0])
    assert "net_delta" not in replay


def test_worker_opposite_encodings_share_gate_chart_and_daily_execution(monkeypatch, capsys):
    from scripts import _ws_run_factor as worker
    from test_portfolio_execution_layer import _panel
    from certalpha import style_attribution

    scores, panel = _panel(95, 32)
    for field in ("open", "close", "volume", "amount", "high", "low"):
        for code in scores.columns:
            panel[field, code] = panel[field, code].astype(float)
    bundle = SimpleNamespace(panel=panel, open_=panel["open"], close=panel["close"],
                             codes=list(scores.columns), corporate_actions=[], universe_type="point_in_time")
    info = dict(universe="hs300", universe_type="point_in_time", source="synthetic",
                days=len(panel), stocks=len(scores.columns))
    monkeypatch.setattr(worker, "_real_panel", lambda **kw: (bundle, panel, info.copy()))
    monkeypatch.setattr(worker, "_fingerprints", lambda cfg: dict(code="a"*64, data="b"*64))
    for k in ("_live", "_record_prescreen_trial", "_record_prescreen_observation",
              "_append_pending", "_trial_count", "_check_duplicate"):
        monkeypatch.setattr(worker, k, Mock(return_value=None))
    monkeypatch.setattr(style_attribution, "exposures", Mock(side_effect=ValueError("no source")))
    runs = []
    for expr, sign in ((LOW, -1), (HIGH, 1)):
        with TemporaryDirectory() as root:
            folder = Path(root) / "isolated"
            folder.mkdir()
            monkeypatch.setattr(sys, "argv", ["worker", "--mode", "prescreen", "--workdir", str(folder),
                "--name", "20日反转", "--factor-id", "offline", "--expression", expr,
                "--data-source", "csmar", "--universe", "hs300", "--start-date", str(panel.index[0])[:10],
                "--end-date", str(panel.index[-1])[:10], "--factor-params-json", json.dumps({"direction": sign})])
            worker.main()
            r = json.loads(capsys.readouterr().out.split("##WS_RESULT## ")[-1])
            runs.append(r)
            m = r["metrics"]
            assert m["selection_sign"] == sign
            assert m["rankic"] == sign * m["raw_rankic"]
            assert m["icir"] == sign * m["raw_icir"]
            assert r["data"]["signal_quality"]["ic_consistent"]
            assert r["statistical_report"]["ic"]["mean"] == pytest.approx(m["rankic"], abs=5e-6)
            assert worker._record_prescreen_observation.call_args.args[1] == m["icir"]
            assert r["status"] == "rejected"
    a, b = runs
    for k in ("rankic", "icir", "group_means", "turnover", "monthly_ic_pos_share"):
        assert a["metrics"][k] == b["metrics"][k]
    assert a["series"]["ic20"] == b["series"]["ic20"]
    assert a["portfolio_execution"]["trade_journal"]["daily"] == b["portfolio_execution"]["trade_journal"]["daily"]
