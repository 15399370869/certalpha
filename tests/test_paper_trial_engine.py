"""Synthetic execution and invariants. No production data or website calls."""
from types import SimpleNamespace
import gzip
import json
import math
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from certalpha import paper_trial as web, paper_trial_engine as engine
from certalpha.chat_prescreen_plan import prescreen_plan
from certalpha.chat_workflow import digest
from certalpha.index_pit_v1 import PIN12


def _request(**overrides):
    form = dict(name="开发测试代理", hypothesis="较高的价格均值对应较高的未来五日收益。",
                family="price_volume", expression="rank(delay(ts_mean(close,5),1))",
                universe="hs300", start_date="2021-11-01", end_date="2022-02-04",
                direction=1, signal_update_days=1, rebalance_days=5, top_n=4, smoothing_window=1)
    plan = prescreen_plan({**form, **overrides})
    return dict(scope="independent_history", plan=plan, version=1, task_id="offline",
                plan_hash=digest(plan), approval=dict(by="local_user", version=1, plan_hash=digest(plan)),
                command=plan["steps"][0]["command"],
                sources=[dict(paper_id="pdf:" + "e"*64, title="合成夹具", published="2022-08-01")])


@pytest.fixture
def market(monkeypatch):
    days = pd.bdate_range("2021-11-01", "2022-02-04")
    tickers = [f"{i + 1:06d}" for i in range(36)]
    t, stock = np.indices((len(days), len(tickers)))
    price = (1000 + stock * 100 + t + np.rint(4 * np.sin(0.15*t + stock))) / 100
    last = price + (stock % 3 - 1) * .01
    active = np.ones_like(price, dtype=bool)
    active[:45, -1] = False
    active[45:, 0] = False
    bars = dict(open=price, low=price-.02, high=price+.02, close=last, volume=2_000_000,
                amount=last*2_000_000, adjustment_factor=1.0, is_listed=True, is_delisted=False,
                listing_date=pd.Timestamp("2010-01-01"), is_st=False, is_suspended=False,
                is_one_price_limit_up=False, is_one_price_limit_down=False, limit_status_known=True,
                has_market_row=True, universe_member=active)
    panel = pd.concat({k: pd.DataFrame(v, index=days, columns=tickers) for k, v in bars.items()}, axis=1)
    panel.columns.names = ["field", "code"]
    daily = [dict(date=str(d.date()), membership_complete=True, expected_members=35, missing_panel_codes=[])
             for d in days]
    panel.attrs["universe_coverage"] = dict(membership_complete=True, daily=daily, index_code="000300",
                                           snapshot_sha256=PIN12)
    info = dict(start=daily[0]["date"], end=daily[-1]["date"], days=len(days), source="CSMAR (fixture)",
                universe="hs300", universe_type="point_in_time", adjustment="csmar_total_return",
                asof_rule="after_close", index_code="000300", pit_source="v1.2", snapshot_sha256=PIN12,
                historical_publication_verified=False)
    bundle = SimpleNamespace(corporate_actions=[])
    monkeypatch.setattr(engine, "_load", lambda cmd: (bundle, panel, info))
    def benchmark(data, port):
        journal = port["trade_journal"]
        return dict(benchmark=dict(name="测试指数", source="测试数据", return_basis="price_return",
                                   base_date=journal["initial_date"],
                                   returns=[{"date": d, "return": .001} for d in journal["dates"]]))
    monkeypatch.setattr("certalpha.portfolio_evaluation.index_inputs", benchmark)
    def gate(item, panel):
        assert item["paper_data_required"] and item["paper_sources"] == ["pdf:" + "e"*64]
        return dict(allowed=False, reason="无正式绑定")
    monkeypatch.setattr("certalpha.paper_data_gate.check_paper_data", gate)
    return bundle, panel, info


def test_execution_is_reconciled_and_independent(market, tmp_path):
    req = _request()
    report = engine.run(req, tmp_path)
    assert report["status"] == "computed" and report["evaluation_only"]
    assert report["data"]["signal_window"]["warmup_days"] == 5
    assert [r["year"] for r in report["years"]] == ["2021", "2022"]
    m = report["metrics"]
    assert m["fills"] and m["costs"]["commission"] > 0
    assert m["gross"] > m["net"] and m["excess"] == pytest.approx(m["net"]-m["benchmark"])
    assert m["net"] == pytest.approx(math.prod(1+y["net"] for y in report["years"]) - 1)
    assert m["benchmark"] == pytest.approx(1.001**(market[2]["days"]-1)-1)
    assert m["base"] == market[2]["start"] and m["end"] == market[2]["end"]
    assert report["signal"] and report["signal"]["days"] > 0
    with gzip.open(tmp_path / "journal.json.gz", "rt", encoding="utf8") as f:
        evidence = json.load(f)
    assert evidence["evaluation_only"] and not evidence["eligible_for_candidate_selection"]
    assert not evidence["gate"]["allowed"]
    assert evidence["request_sha256"] == digest(req)
    assert evidence["journal"]["complete"]
    assert not any(x["instrument"] == "000036" and x["date"] < "2022-01-03"
                   for x in evidence["journal"]["trades"])
    text = web.render(req, report)
    assert "扣费后累计" in text and "无正式绑定" in text and "待核验与限制" in text
    assert text.index("扣费后累计") < text.index("待核验与限制") < text.index("无正式绑定")
    assert req["command"]["hypothesis"] in text and "总回报复权" in text
    assert "按选股得分" in text and "逐级上升" in text
    verified = web._review_journal(tmp_path, req, report)
    assert verified == []
    with pytest.raises(ValueError, match="身份"):
        web._review_journal(tmp_path, dict(req, task_id="different"), report)


def test_local_signal_view_preserves_membership_values_and_snapshot(market):
    from certalpha.paper_data_gate import panel_fingerprint
    import copy
    bundle, panel, info = market
    cmd = _request()["command"]
    before = copy.deepcopy(panel.attrs)
    mask = engine._members(cmd, bundle, panel, info)
    view = engine._values_for_signal(panel)
    assert before == panel.attrs and not view.attrs
    assert panel_fingerprint(panel) == panel_fingerprint(view)
    expected, dates = engine._signal(cmd, panel, mask)
    actual, actual_dates = engine._signal(cmd, view, mask)
    pd.testing.assert_frame_equal(actual, expected)
    assert actual_dates == dates and panel.attrs == before


def test_readable_evidence_gaps_are_bounded_and_do_not_leak_paths():
    problems = [dict(reason="production_anomalies", count=50, examples=[
        dict(instrument="000001", observed_date="2020-05-07", reason="上下限证据不一致",
             row_source_ref="local/secrets", fields=["limit_status"])] * 10)]
    examples = web._quality_examples(problems)
    assert len(examples) == 1 and "000001" in examples[0] and "2020-05-07" in examples[0]
    assert "上下限证据不一致" in examples[0] and "local/secrets" not in str(examples)


@pytest.mark.parametrize("field", ["snapshot_sha256", "universe_type", "source", "index_code", "asof_rule"])
def test_no_static_snapshot_demo_or_mismatched_roster(market, tmp_path, field):
    market[2][field] = "wrong"
    with pytest.raises(ValueError, match="CSMAR"):
        engine.run(_request(), tmp_path)
    assert not (tmp_path / "journal.json.gz").exists()


def test_truncated_missing_roster_is_blocked(market, tmp_path):
    market[1].attrs["universe_coverage"]["daily"][4]["expected_members"] += 1
    with pytest.raises(ValueError, match="成分"):
        engine.run(_request(), tmp_path)


def test_no_as_of_or_protocol_fallback(market, tmp_path, monkeypatch):
    avoid = Mock(side_effect=AssertionError("must not load"))
    monkeypatch.setattr(engine, "_load", avoid)
    request = _request()
    request["command"]["direction"] = -1
    with pytest.raises(ValueError, match="冻结"):
        engine.run(request, tmp_path)
    for value in ("static", "demo"):
        request = _request()
        request["command"]["data_source"] = value
        with pytest.raises(ValueError):
            engine.run(request, tmp_path)
    assert not avoid.called


def test_no_sign_optimization(market):
    cmd = _request()["command"]
    _, panel, _ = market
    mask = panel["universe_member"]
    high, warm = engine._signal(cmd, panel, mask)
    low, dates = engine._signal(dict(cmd, direction=-1), panel, mask)
    pd.testing.assert_frame_equal(low, -high)
    assert warm == dates
    assert high.iloc[1].isna().iloc[-1]
    assert high.iloc[-1].isna().iloc[0]


def test_failed_execution_never_publishes_prefix(market, tmp_path, monkeypatch):
    req = _request()
    monkeypatch.setattr("certalpha.portfolio_execution.safe_portfolio_execution",
                        lambda *a, **k: dict(status="INSUFFICIENT_EXECUTION_EVIDENCE", reason="交易中断"))
    web._write(tmp_path / "request.json", dict(request=req, request_sha256=digest(req)))
    engine.main(tmp_path)
    body = json.loads((tmp_path / "worker.json").read_bytes())
    assert body["report"]["status"] == "not_evaluated" and "交易中断" in body["report"]["reason"]
    assert "metrics" not in body["report"] and not (tmp_path / "journal.json.gz").exists()


def test_missing_label_is_not_used_to_filter_trades_and_no_benchmark_fabricated(market, tmp_path, monkeypatch):
    _, panel, _ = market
    monkeypatch.setattr("certalpha.portfolio_evaluation.index_inputs", lambda *a: dict(benchmark_gap="指数缺口"))
    from certalpha.panel_loader import build_fwd_returns
    def missing(*a, **kw):
        labels = build_fwd_returns(*a, **kw)
        labels.iloc[15, 32] = float("nan")
        return labels
    monkeypatch.setattr("certalpha.panel_loader.build_fwd_returns", missing)
    result = engine.run(_request(), tmp_path)
    assert result["status"] == "computed" and result["metrics"]["fills"]
    assert result["metrics"]["benchmark"] is None and result["metrics"]["excess"] is None
    assert all(r["difference"] is None for r in result["years"])
    assert result["signal"] is None
    assert result["observed_signal"]["missing"]["forward_return"] == 1
    assert result["observed_signal"]["total"] - result["observed_signal"]["pairs"] == 1
    assert any("缺到期收益 1 个" in gap for gap in result["gaps"])
    assert "指数缺口" in result["gaps"]
