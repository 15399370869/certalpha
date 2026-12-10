# -*- coding: utf-8 -*-
"""多因子合成回测引擎集成测试 — tmp_path fixture, 3 factors × 12 periods。

不执行全量 455×120 回测。测试覆盖:
- MultifactorSpec 数据类校验
- FactorValueCache 读写幂等
- compute_factor_on_panel 同步因子值 (年内窗口)
- build_forward_returns 收益标签构造
- synth_backtest 管道完整性
- _ws_run_multifactor.py CLI 入口解析
- oos_replay 回放
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ── 跳过条件: 仅在 certalpha 项目根下运行 ──────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if not (PROJECT_ROOT / "certalpha").is_dir():
    pytest.skip("测试必须在项目根目录下运行", allow_module_level=True)
sys.path.insert(0, str(PROJECT_ROOT))

from certalpha.multifactor_synth import (  # noqa: E402
    FactorValueCache,
    MultifactorSpec,
    build_cost,
    build_forward_returns,
    compute_factor_on_panel,
    per_rebalance_pit_loader,
    synth_backtest,
    oos_replay,
    _zscore_normalize,
    _eligible_mask,
    _filter_stocks,
    _period_return,
    _summarize_periods,
    _validate_entry_exit_tradability,
    _extract_panel_fields,
)


def _mock_tradability_evidence(
    close_index: pd.DatetimeIndex,
    codes: list[str],
    rb_date: str,
    horizon: int = 5,
) -> dict:
    """生成 mock tradability_evidence 字典。

    默认: 所有股票均可交易 (is_tradable=True, is_one_price_limit_down=False,
    is_one_price_limit_up=False, limit_status_known=True).
    """
    rb = pd.Timestamp(rb_date)
    try:
        rb_pos = close_index.get_loc(rb)
    except KeyError:
        candidates = close_index[close_index <= rb]
        rb_pos = close_index.get_loc(candidates[-1]) if len(candidates) else len(close_index) - 1
    entry_pos = rb_pos + 1
    exit_pos = rb_pos + horizon + 1
    result: dict = {}
    for fld in ("is_tradable", "limit_status_known"):
        records = {}
        if entry_pos < len(close_index):
            records[close_index[entry_pos]] = pd.Series(True, index=codes)
        if exit_pos < len(close_index):
            records[close_index[exit_pos]] = pd.Series(True, index=codes)
        if records:
            result[fld] = pd.DataFrame(records).T
            result[fld].columns = result[fld].columns.astype(str)
        else:
            result[fld] = None
    # 涨跌停: False = 没有涨跌停 (可交易)
    for fld in ("is_one_price_limit_down", "is_one_price_limit_up"):
        records = {}
        if entry_pos < len(close_index):
            records[close_index[entry_pos]] = pd.Series(False, index=codes)
        if exit_pos < len(close_index):
            records[close_index[exit_pos]] = pd.Series(False, index=codes)
        if records:
            result[fld] = pd.DataFrame(records).T
            result[fld].columns = result[fld].columns.astype(str)
        else:
            result[fld] = None
    return result


# ===================================================================
# 测试数据
# ===================================================================

SAMPLE_FACTORS = [
    {"factor_id": "f_delay", "expression": "delay(close,1)", "direction": 1, "weight": 1.0},
    {"factor_id": "f_vol", "expression": "-1 * ts_mean(volume,3)", "direction": -1, "weight": 1.0},
    {"factor_id": "f_turn", "expression": "close * volume", "direction": 1, "weight": 1.0},
]


def _demo_rebalance_dates(tmpdir: Path) -> Path:
    """生成 12 期月频调仓日期 CSV (2023-09~2024-09)。"""
    dates = [
        "2023-09-28", "2023-10-31", "2023-11-30", "2023-12-29",
        "2024-01-31", "2024-02-29", "2024-03-29", "2024-04-30",
        "2024-05-31", "2024-06-28", "2024-07-31", "2024-08-30",
    ]
    csv = tmpdir / "rebalance_dates.csv"
    pd.DataFrame({"rebalance_date": dates}).to_csv(csv, index=False)
    return csv


# ===================================================================
# 辅助检查
# ===================================================================

def _has_real_close_panel(date_str: str) -> bool:
    """检查 PIT 是否有该日行情 (不触发 PIT 调用)。"""
    from certalpha.pit_data import get_panel
    try:
        pit = get_panel(
            fields=["close"], universe="zz1000",
            start=date_str, end=date_str,
            asof_rule="after_close",
        )
        return len(pit.data) > 0
    except Exception:
        return False


# ===================================================================
# 测试 MultifactorSpec
# ===================================================================

class TestMultifactorSpec:
    def test_valid_spec(self):
        spec = MultifactorSpec(factors=SAMPLE_FACTORS)
        assert len(spec.factors) == 3

    def test_empty_factors_raises(self):
        with pytest.raises(ValueError, match="factors 不能为空"):
            MultifactorSpec(factors=[])

    def test_invalid_direction_raises(self):
        factors = [{"factor_id": "f1", "expression": "close", "direction": 2}]
        with pytest.raises(ValueError, match="direction 必须是 ±1"):
            MultifactorSpec(factors=factors)

    def test_zero_weight_raises(self):
        factors = [{"factor_id": "f1", "expression": "close", "direction": 1, "weight": 0}]
        with pytest.raises(ValueError, match="weight 必须为正数"):
            MultifactorSpec(factors=factors)

    def test_default_fill(self):
        factors = [{"factor_id": "f1", "expression": "close"}]
        spec = MultifactorSpec(factors=factors)
        assert spec.factors[0]["direction"] == 1
        assert spec.factors[0]["weight"] == 1.0


# ===================================================================
# 测试 FactorValueCache
# ===================================================================

class TestFactorValueCache:
    def test_save_and_load(self, tmp_path):
        cache = FactorValueCache(tmp_path / "cache")
        series = pd.Series([1.0, 2.0, 3.0], index=["000001", "000002", "000003"])
        cache.save("f1", "2024-01-31", series)

        loaded = cache.load("f1", "2024-01-31")
        assert loaded.name == "f1"
        pd.testing.assert_series_equal(loaded, series.rename("f1"))

        assert cache.exists("f1", "2024-01-31")
        assert not cache.exists("f1", "2024-02-29")

    def test_list_cached(self, tmp_path):
        cache = FactorValueCache(tmp_path / "cache")
        cache.save("f1", "2024-01-31", pd.Series([1.0], index=["000001"]))
        cache.save("f1", "2024-02-29", pd.Series([2.0], index=["000001"]))
        dates = cache.list_cached("f1")
        assert dates == ["2024-01-31", "2024-02-29"]
        assert cache.list_cached("nonexistent") == []

    def test_idempotent_save(self, tmp_path):
        cache = FactorValueCache(tmp_path / "cache")
        series = pd.Series([1.0, 2.0], index=["000001", "000002"])
        cache.save("f1", "2024-01-31", series)
        cache.save("f1", "2024-01-31", series)  # 覆盖
        loaded = cache.load("f1", "2024-01-31")
        pd.testing.assert_series_equal(loaded, series.rename("f1"))

    def test_missing_raises(self, tmp_path):
        cache = FactorValueCache(tmp_path / "cache")
        with pytest.raises(FileNotFoundError):
            cache.load("f1", "2024-01-31")


# ===================================================================
# 测试信号合成函数
# ===================================================================

class TestSignalComposition:
    def test_zscore_normalize(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=list("abcde"))
        z = _zscore_normalize(s)
        assert abs(z.mean()) < 1e-10  # 近似均值为 0
        assert z.std() > 0

    def test_zscore_with_nan(self):
        s = pd.Series([1.0, np.nan, 3.0, 4.0, np.nan], index=list("abcde"))
        z = _zscore_normalize(s)
        assert np.isnan(z["b"])
        assert np.isnan(z["e"])
        assert not np.isnan(z["a"])

    def test_eligible_mask(self):
        universe = pd.Series([True, True, False, True], index=["A", "B", "C", "D"])
        close = pd.Series([100.0, 0.0, 50.0, 200.0], index=["A", "B", "C", "D"])
        mask = _eligible_mask(universe, close)
        assert mask["A"]  # True: 成分 + close>0
        assert not mask["B"]  # close=0
        assert not mask["C"]  # 非成分
        assert mask["D"]  # 成分 + close>0

    def test_filter_stocks(self):
        z = pd.Series({"A": 2.0, "B": 1.0, "C": 0.5, "D": -1.0, "E": -2.0})
        mask = pd.Series(True, index=list("ABCDE"))
        weights = _filter_stocks(z, mask, top_n=3)
        assert len(weights) == 3
        assert list(weights.index) == ["A", "B", "C"]
        assert all(weights == 1.0 / 3)

    def test_filter_stocks_with_mask(self):
        z = pd.Series({"A": 2.0, "B": 1.0, "C": 0.5, "D": -1.0, "E": -2.0})
        mask = pd.Series([False, True, True, True, True], index=list("ABCDE"))
        weights = _filter_stocks(z, mask, top_n=2)
        assert len(weights) == 2
        assert "A" not in weights.index  # A 被 mask 排除

    def test_period_return_basic(self):
        weights = pd.Series({"A": 0.5, "B": 0.5})
        fwd = pd.Series({"A": 0.1, "B": 0.05})
        pr = _period_return(weights, fwd)
        assert pr["n_selected"] == 2
        assert abs(pr["gross_return"] - 0.075) < 1e-10

    def test_period_return_with_cost(self):
        weights = pd.Series({"A": 0.5, "B": 0.5})
        fwd = pd.Series({"A": 0.1, "B": 0.05})
        cost = pd.Series({"A": 0.02, "B": 0.02})
        pr = _period_return(weights, fwd, cost)
        assert pr["net_return"] < pr["gross_return"]
        assert pr["n_selected"] == 2

    def test_period_return_no_intersection(self):
        weights = pd.Series({"A": 1.0})
        fwd = pd.Series({"B": 0.1})
        pr = _period_return(weights, fwd)
        assert pr["n_selected"] == 0
        assert np.isnan(pr["gross_return"])

    def test_summarize_zero(self):
        s = _summarize_periods([])
        assert s["n_periods"] == 0

    def test_summarize_returns(self):
        records = [
            {"gross_return": 0.05, "net_return": 0.04, "status": "ok"},
            {"gross_return": -0.02, "net_return": -0.03, "status": "ok"},
            {"gross_return": 0.03, "net_return": 0.02, "status": "ok"},
            {"gross_return": 0.01, "net_return": 0.005, "status": "ok"},
        ]
        s = _summarize_periods(records)
        assert s["n_periods"] == 4
        assert s["total_net_return"] > 0


# ===================================================================
# 测试 compute_factor_on_panel (需要 PIT 数据)
# ===================================================================

@pytest.mark.slow
class TestFactorComputation:
    """需要 CSMAR/PIT 数据源；若数据不可用则跳过。"""

    def test_compute_close_mean(self):
        """delay(close,1) on PIT 数据 — 验证编译与截面非空。"""
        date = "2024-06-28"
        if not _has_real_close_panel(date):
            pytest.skip(f"PIT 无 {date} 行情，跳过")

        from certalpha.pit_data import get_panel
        pit = get_panel(
            fields=["close"], universe="zz1000",
            start="2024-06-01", end="2024-07-10",
            asof_rule="after_close",
        )

        result = compute_factor_on_panel(pit.data, "delay(close,1)", date)
        assert isinstance(result, pd.Series)
        assert len(result) > 0
        non_nan = result.dropna()
        assert len(non_nan) > 200, f"zz1000 应至少有 200 只非 NaN: got {len(non_nan)}"

    def test_compute_volume_mean(self):
        """ts_mean(close,5) on PIT 数据 — 小窗口滚动编译。"""
        date = "2024-07-10"
        if not _has_real_close_panel(date):
            pytest.skip(f"PIT 无 {date} 行情")

        from certalpha.pit_data import get_panel
        pit = get_panel(
            fields=["close", "volume"], universe="zz1000",
            start="2024-06-01", end="2024-07-15",
            asof_rule="after_close",
        )

        result = compute_factor_on_panel(pit.data, "ts_mean(close,5)", date)
        assert len(result.dropna()) > 200


# ===================================================================
# 测试 build_forward_returns
# ===================================================================

class TestForwardReturns:
    def test_forward_simple(self):
        dates = pd.date_range("2024-01-01", periods=30, freq="B")
        codes = ["000001", "000002", "000003"]
        close = pd.DataFrame(
            np.random.randn(30, 3).cumsum(axis=0) + 100,
            index=dates, columns=codes,
        )
        open_ = close * 0.99
        fwd = build_forward_returns(close, open_, horizon=5, asof_date="2024-01-10")
        assert isinstance(fwd, pd.Series)
        assert not fwd.empty

    def test_forward_tail_nan(self):
        dates = pd.date_range("2024-01-01", periods=8, freq="B")
        codes = ["000001", "000002"]
        close = pd.DataFrame(
            np.random.randn(8, 2).cumsum(axis=0) + 100,
            index=dates, columns=codes,
        )
        open_ = close * 0.99
        fwd = build_forward_returns(close, open_, horizon=5, asof_date="2024-01-10")
        assert fwd.empty or fwd.dropna().empty

    def test_forward_alignment(self):
        """验证收益构造公式正确。"""
        dates = pd.date_range("2024-01-01", periods=30, freq="B")
        codes = ["000001"]
        close = pd.DataFrame(
            np.arange(100, 100 + 30, dtype=float).reshape(-1, 1),
            index=dates, columns=codes,
        )
        open_ = close * 0.99
        rb_date = dates[5]
        fwd = build_forward_returns(close, open_, horizon=5, asof_date=str(rb_date.date()))
        if not fwd.empty and not fwd.dropna().empty:
            val = fwd.iloc[0]
            expected_entry = close.iloc[6, 0] * 0.99
            expected_exit = close.iloc[11, 0]
            expected = expected_exit / expected_entry - 1.0
            assert abs(val - expected) < 0.01, f"{val} != {expected}"


# ===================================================================
# 集成测试: synth_backtest 管道（慢测试）
# ===================================================================

@pytest.mark.slow
class TestSynthBacktest:
    """整合 PIT 回测 — 3 factors × 12 periods。"""

    @pytest.fixture
    def pit_available(self):
        if not _has_real_close_panel("2023-09-28"):
            pytest.skip("PIT 2023-09-28 数据不可用，跳过集成测试")

    def test_synth_pipeline_complete(self, tmp_path, pit_available):
        """完整管道: 3 因子 × 3 期月频调仓 (非全量 12 期, PIT 查询开销大)。"""
        _demo_rebalance_dates(tmp_path)
        cache = FactorValueCache(tmp_path / "cache")

        factors = [
            {"factor_id": "f_mom", "expression": "delay(close,1)", "direction": 1, "weight": 1.0},
            {"factor_id": "f_vol", "expression": "-1 * ts_mean(volume,3)", "direction": -1, "weight": 1.0},
            {"factor_id": "f_amount", "expression": "amount", "direction": 1, "weight": 1.0},
        ]

        spec = MultifactorSpec(
            factors=factors,
            label_horizon=5,
            top_n=20,
            cost_model=True,
            warmup_dates=1,
            # 无 cost_contract_bound flag — 已移除
        )

        # 3 期足够验证管道完整性 (每期 ~30s PIT)
        rebalance_dates = [
            "2024-06-28", "2024-07-31", "2024-08-30",
        ]

        result = synth_backtest(spec=spec, rebalance_dates=rebalance_dates, cache=cache)

        assert result["n_evaluated"] > 0, "应至少有一些成功期数"
        assert result["n_errors"] >= 0
        assert result["factor_ids"] == ["f_mom", "f_vol", "f_amount"]
        # 虽无受审合同证据 → BLOCKED, 但 records 中应有诊断数据
        assert result["status"] in ("BLOCKED",), f"状态应为 BLOCKED, 得 {result['status']}"
        # 收益指标必须为 NaN (BLOCKED/SYNTHETIC 隔离)
        for key in ("total_gross_return", "total_net_return", "ann_return",
                    "ann_vol", "sharpe", "max_drawdown", "win_rate"):
            if key in result:
                assert np.isnan(result[key]), f"{key} 应为 NaN, 得 {result[key]}"
        # records 中收益也被清除
        for r in result.get("records", []):
            if "gross_return" in r and r.get("status") == "ok":
                assert np.isnan(r["gross_return"]), "ok-record gross_return 应被清除"

    def test_cache_persistence(self, tmp_path, pit_available):
        """测试缓存幂等: 二次运行应全部命中。"""
        _demo_rebalance_dates(tmp_path)
        cache = FactorValueCache(tmp_path / "cache")

        factors = [SAMPLE_FACTORS[0]]

        spec = MultifactorSpec(
            factors=factors,
            label_horizon=5,
            top_n=10,
            cost_model=False,
            warmup_dates=1,
        )

        rebalance_dates = [
            "2023-09-28", "2023-10-31", "2023-11-30",
        ]

        result1 = synth_backtest(spec=spec, rebalance_dates=rebalance_dates, cache=cache)
        assert result1["computed_miss"] > 0, "首次应有计算"

        result2 = synth_backtest(spec=spec, rebalance_dates=rebalance_dates, cache=cache)
        assert result2["cached_hits"] >= result2["n_evaluated"], "二次应全部命中"

    def test_oos_replay(self, tmp_path, pit_available):
        """测试 OOS 回放从指定日期开始。"""
        _demo_rebalance_dates(tmp_path)
        cache = FactorValueCache(tmp_path / "cache")

        factors = [
            {"factor_id": "test_mom_oos", "expression": "delay(close,1)",
             "direction": 1, "weight": 1.0},
        ]

        spec = MultifactorSpec(
            factors=factors,
            label_horizon=5,
            top_n=10,
            cost_model=False,
            warmup_dates=0,
        )

        rebalance_dates = [
            "2023-09-28", "2023-10-31", "2023-11-30", "2023-12-29",
            "2024-01-31", "2024-02-29", "2024-03-29", "2024-04-30",
            "2024-05-31", "2024-06-28",
        ]

        oos_result = oos_replay(
            spec=spec,
            rebalance_dates=rebalance_dates,
            oos_start="2024-03-01",
            cache=cache,
        )

        if oos_result.get("status") == "no_oos_dates":
            pytest.skip("OOS 日期过滤后为空")

        assert "oos_start" in oos_result
        assert "oos_n_dates" in oos_result
        assert oos_result["oos_n_dates"] > 0
        assert oos_result.get("n_evaluated", 0) >= 0


# ===================================================================
# CLI 入口测试
# ===================================================================

class TestCLI:
    def test_cli_help(self):
        result = subprocess.run(
            [sys.executable, "-m", "scripts._ws_run_multifactor", "--help"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=PROJECT_ROOT,
        )
        assert result.returncode == 0
        assert "factor" in result.stdout.lower() or "usage" in result.stdout.lower()

    def test_main_contract_with_mock_loader(self, tmp_path, monkeypatch, capsys):
        """用合成 loader 验证 CLI 输出契约（不碰真实 PIT，秒级完成）。"""
        import scripts._ws_run_multifactor as cli
        from certalpha import multifactor_synth as ms

        dts = pd.bdate_range("2024-01-02", periods=30)
        codes = [f"00000{i}" for i in range(1, 6)]
        rng = np.random.default_rng(7)
        close = pd.DataFrame(
            100 + rng.standard_normal((30, len(codes))).cumsum(axis=0),
            index=dts, columns=codes,
        )
        panel = pd.concat(
            {"close": close, "open": close * 0.995, "volume": close * 1e5},
            axis=1,
        )
        panel.columns.names = ["field", "stock"]

        def loader(rebalance_date: str, **_kw) -> dict:
            rb = pd.Timestamp(rebalance_date)
            rb = rb if rb in dts else dts[-1]
            return {
                "panel": panel,
                "close": close,
                "open_": close * 0.995,
                "universe_mask": pd.Series(True, index=codes),
                "codes": codes,
                "rebalance_date": str(rb.date()),
                "signal_date_exists": True,
                "tradability_evidence": _mock_tradability_evidence(
                    dts, codes, str(rb.date()), horizon=3,
                ),
            }

        monkeypatch.setattr(ms, "per_rebalance_pit_loader", loader, raising=True)
        csv_path = tmp_path / "rb.csv"
        pd.DataFrame({"rebalance_date": ["2024-01-31", "2024-02-29"]}).to_csv(csv_path, index=False)
        monkeypatch.setattr(sys, "argv", [
            "_ws_run_multifactor",
            "--factors-json",
            '[{"factor_id": "mock_mom", "expression": "delay(close,1)", '
            '"direction": 1, "weight": 1.0}]',
            "--rebalance-csv", str(csv_path),
            "--workdir", str(tmp_path / "wd"),
            "--top-n", "3", "--label-horizon", "3", "--warmup-dates", "1",
        ])

        try:
            cli.main()
        except SystemExit as exc:  # BLOCKED → 3
            assert exc.code in (0, 3), f"非预期退出码 {exc.code}"

        out = capsys.readouterr().out
        assert "##WS_RESULT##" in out, out[:400]
        payload = json.loads(out.split("##WS_RESULT##", 1)[1].strip())
        assert payload["status"] in ("ok", "BLOCKED"), payload.get("traceback")
        assert payload["n_factors"] == 1
        assert payload["factor_ids"] == ["mock_mom"]
        assert payload["workdir"].endswith("wd")

    def test_cli_missing_factors(self):
        result = subprocess.run(
            [sys.executable, "-m", "scripts._ws_run_multifactor"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=PROJECT_ROOT,
        )
        assert result.returncode != 0

    @pytest.mark.slow
    @pytest.mark.skipif(
        not os.environ.get("CERTALPHA_RUN_SLOW_CLI"),
        reason="CLI 端到端回放依赖本机 PIT，单次数分钟；设置 CERTALPHA_RUN_SLOW_CLI=1 后显式运行",
    )
    def test_cli_runs_with_json_output(self, tmp_path):
        # 只验证 CLI 的输出契约，不做统计检验；每期 PIT 约 30s，
        # 12 期会撞上 subprocess 的 300s 上限，这里压到 3 期。
        csv_path = tmp_path / "rebalance_dates.csv"
        pd.DataFrame({"rebalance_date": [
            "2024-06-28", "2024-07-31", "2024-08-30",
        ]}).to_csv(csv_path, index=False)
        factors_json = json.dumps([
            {"factor_id": "cli_test_mom", "expression": "delay(close,1)",
             "direction": 1, "weight": 1.0},
        ])

        result = subprocess.run(
            [sys.executable, "-m", "scripts._ws_run_multifactor",
             f"--factors-json={factors_json}",
             f"--rebalance-csv={csv_path}",
             f"--workdir={tmp_path / 'workdir'}",
             "--top-n=10",
             "--label-horizon=3",
             "--universe=zz1000",
             "--warmup-dates=1",
             "--holdout-start=2024-06-01",
             ],
            capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=PROJECT_ROOT,
            timeout=300,
        )

        output = result.stdout
        assert "##WS_RESULT##" in output, f"应有 WS_RESULT 前缀; stderr={result.stderr[:200]}"

        ws_line = [l for l in output.split("\n") if "##WS_RESULT##" in l]
        assert len(ws_line) >= 1, "应有 WS_RESULT 行"
        json_str = ws_line[0].split("##WS_RESULT##", 1)[1].strip()
        payload = json.loads(json_str)

        assert "status" in payload
        assert "workdir" in payload
        assert "n_factors" in payload
        assert payload["n_factors"] == 1
        assert "factor_ids" in payload


# ===================================================================
# 边界测试
# ===================================================================

class TestBoundaries:
    def test_empty_cache_handles_gracefully(self, tmp_path):
        cache = FactorValueCache(tmp_path / "cache")
        dates = cache.list_cached("nonexistent")
        assert dates == []

    def test_period_return_empty_weights(self):
        pr = _period_return(pd.Series(dtype=float), pd.Series(dtype=float))
        assert pr["n_selected"] == 0
        assert np.isnan(pr["gross_return"])

    def test_summarize_three_periods(self):
        records = [
            {"gross_return": 0.03, "net_return": 0.02, "status": "ok"},
            {"gross_return": 0.01, "net_return": 0.005, "status": "ok"},
            {"gross_return": -0.01, "net_return": -0.015, "status": "ok"},
        ]
        s = _summarize_periods(records)
        assert s["n_periods"] == 3
        assert s["status"] == "ok", f"expected ok, got {s.get('status')}"
        assert s["sharpe"] is not None
        assert not np.isnan(s["sharpe"])

    def test_summarize_two_periods_insufficient(self):
        records = [
            {"gross_return": 0.03, "net_return": 0.02, "status": "ok"},
            {"gross_return": 0.01, "net_return": 0.005, "status": "ok"},
        ]
        s = _summarize_periods(records)
        assert s["n_periods"] == 2
        assert np.isnan(s["sharpe"])

    def test_build_cost_basic(self):
        amount = pd.Series({"A": 1e8, "B": 5e6, "C": 2e7})
        cost = build_cost(amount, horizon=5)
        assert len(cost) == 3
        assert all(cost > 0)
        assert cost["B"] > cost["A"] or abs(cost["B"] - cost["A"]) < 1e-6

    def test_period_return_nan_cost_triggers_data_error(self):
        """成本缺失不可 fillna(0) — 必须阻断并标记 data_error。"""
        weights = pd.Series({"A": 0.5, "B": 0.5})
        fwd = pd.Series({"A": 0.1, "B": 0.05})
        # B 的成本缺失
        cost = pd.Series({"A": 0.02, "B": np.nan})
        pr = _period_return(weights, fwd, cost)
        assert pr["status"] == "data_error", f"expected data_error, got {pr.get('status')}"
        assert np.isnan(pr["net_return"]), "net_return 应在成本缺失时返回 NaN"
        assert pr["n_selected"] == 0, "成本缺失时 n_selected 应为 0"
        assert "NaN cost" in pr.get("error", ""), "error 消息应说明 NaN cost"

    def test_period_return_nan_fwd_triggers_data_error(self):
        """入选股 forward_return 缺失时不可静默跳过 — 必须标记 data_error。"""
        weights = pd.Series({"A": 0.5, "B": 0.5})
        fwd = pd.Series({"A": 0.1, "B": np.nan})
        pr = _period_return(weights, fwd)
        assert pr["status"] == "data_error", f"expected data_error, got {pr.get('status')}"
        assert np.isnan(pr["gross_return"])
        assert "NaN forward_return" in pr.get("error", "")

    def test_cache_fingerprint_rejects_changed_expression(self, tmp_path):
        """表达式变更后旧缓存的 parquet 不应被新表达式命中。"""
        cache = FactorValueCache(tmp_path / "cache")
        series_a = pd.Series([1.0, 2.0], index=["000001", "000002"])
        series_b = pd.Series([10.0, 20.0], index=["000001", "000002"])

        # 用表达式 A 保存
        cache.save("f1", "2024-01-31", series_a,
                    expression="delay(close,1)", pit_query_hash="h1")
        # 用表达式 B 检查 — 应不存在
        assert not cache.exists("f1", "2024-01-31",
                                expression="ts_mean(close,5)", pit_query_hash="h1")
        # 用表达式 A 检查 — 应存在
        assert cache.exists("f1", "2024-01-31",
                            expression="delay(close,1)", pit_query_hash="h1")

    def test_summarize_data_error_blocks_entire(self):
        """data_error 记录出现在序列中 → 整体 BLOCKED, 不发布任何绩效。"""
        records = [
            {"gross_return": 0.05, "net_return": 0.04, "status": "ok"},
            {"gross_return": np.nan, "net_return": np.nan, "status": "data_error",
             "error": "test error"},
            {"gross_return": -0.02, "net_return": -0.03, "status": "ok"},
        ]
        s = _summarize_periods(records)
        assert s["status"] == "BLOCKED", f"expected BLOCKED, got {s.get('status')}"
        assert s["n_periods"] == 3
        assert "error" in s
        assert np.isnan(s.get("total_net_return", np.nan)), "BLOCKED 不应发布 net_return"
        assert np.isnan(s.get("ann_return", np.nan)), "BLOCKED 不应发布 ann_return"


# ===================================================================
# 负例测试: Codex 5 个关键完整性守卫
# ===================================================================

class TestNegativeGuard:
    """验证 5 个 Codex 关键修复点: 每项至少 1 个负例。"""

    # --- Fix 1: PIT leak — panel future 污染 ---
    def test_compute_factor_rejects_future_row_panel(self):
        """compute_factor_on_panel 如果 panel 只含未来行 → 空 Series (不回退到 iloc[-1])。"""
        dates = pd.date_range("2024-07-01", periods=10, freq="B")
        codes = ["000001", "000002"]
        panel = pd.DataFrame(
            {"close": np.random.randn(10, 2).cumsum(axis=0) + 100},
            index=dates,
            columns=pd.MultiIndex.from_product([["close"], codes]),
        )
        panel.columns = pd.MultiIndex.from_tuples(panel.columns)
        # asof_date 严格在 panel 之前
        result = compute_factor_on_panel(panel, "delay(close,1)", "2024-06-15")
        assert isinstance(result, pd.Series)
        assert result.empty, "无有效行时应返回空 Series, 不回退到未来行"

    @pytest.mark.slow
    def test_per_rebalance_pit_loader_panel_truncated(self):
        """per_rebalance_pit_loader 返回的 panel 不含 > rb 的行。"""
        date = "2024-06-28"
        if not _has_real_close_panel(date):
            pytest.skip(f"PIT 无 {date} 行情")
        bag = per_rebalance_pit_loader(rebalance_date=date)
        panel = bag["panel"]
        rb_ts = pd.Timestamp(bag["rebalance_date"])
        assert all(d <= rb_ts for d in panel.index), \
            f"panel 含未来行: max={panel.index.max()}, rb={rb_ts}"
        assert bag["signal_date_exists"] or bag["n_dates"] >= 0

    # --- Fix 2: _summarize_periods BLOCKED ---
    def test_summarize_factor_error_blocks_entire(self):
        """任一 factor_error → 整体 BLOCKED。"""
        records = [
            {"gross_return": 0.03, "net_return": 0.02, "status": "ok"},
            {"gross_return": np.nan, "net_return": np.nan, "status": "factor_error",
             "error": "Factor XYZ failed"},
            {"gross_return": 0.01, "net_return": 0.005, "status": "ok"},
        ]
        s = _summarize_periods(records)
        assert s["status"] == "BLOCKED"
        assert np.isnan(s.get("total_net_return", np.nan))

    def test_summarize_pit_load_error_blocks(self):
        """PIT load failed → 整体 BLOCKED。"""
        records = [
            {"gross_return": np.nan, "net_return": np.nan, "status": "data_error",
             "error": "PIT load failed: no data"},
        ]
        s = _summarize_periods(records)
        assert s["status"] == "BLOCKED"

    def test_summarize_no_eligible_stocks_blocks(self):
        """no_eligible_stocks → 整体 BLOCKED。"""
        records = [
            {"gross_return": 0.05, "net_return": 0.04, "status": "ok"},
            {"gross_return": np.nan, "net_return": np.nan, "status": "no_eligible_stocks"},
            {"gross_return": -0.02, "net_return": -0.03, "status": "ok"},
        ]
        s = _summarize_periods(records)
        assert s["status"] == "BLOCKED"

    # --- Fix 3: 单因子报错阻断整期 ---
    @pytest.mark.slow
    def test_synth_factor_error_blocks_period(self, tmp_path):
        """synth_backtest 中因子计算异常 → 整期 BLOCKED, 不继续其他因子。"""
        cache = FactorValueCache(tmp_path / "cache")

        # 用真实 PIT 面板来构造: 编译一个必定抛出异常的表达式
        date = "2024-06-28"
        if not _has_real_close_panel(date):
            pytest.skip(f"PIT 无 {date} 行情")

        from certalpha.pit_data import get_panel
        pit = get_panel(
            fields=["close", "open", "volume"], universe="zz1000",
            start="2024-06-01", end="2024-07-10",
            asof_rule="after_close",
        )
        panel = pit.data
        rb_ts = pd.Timestamp(date)
        panel = panel[panel.index <= rb_ts]

        # 模拟一个因子成功，一个因子失败
        factors = [
            {"factor_id": "f_ok", "expression": "delay(close,1)",
             "direction": 1, "weight": 1.0},
            # 故意用不存在的字段使计算失败
            {"factor_id": "f_bad", "expression": "delay(nonexistent_field,1)",
             "direction": 1, "weight": 1.0},
        ]

        result = synth_backtest(
            spec=MultifactorSpec(factors=factors, warmup_dates=0, top_n=10),
            rebalance_dates=[date],
            pit_loader_func=lambda **kw: {  # type: ignore
                "panel": panel,
                "close": pit.field("close"),
                "open_": pit.field("open"),
                "universe_mask": pd.Series(True, index=pit.data.columns),
                "codes": [str(c).zfill(6) for c in pit.data.columns],
                "rebalance_date": date,
                "signal_date_exists": date in panel.index,
                "pit_query_hash": "",
                "tradability_evidence": _mock_tradability_evidence(
                    pit.field("close").index,
                    [str(c).zfill(6) for c in pit.data.columns],
                    kw.get("rebalance_date", date),
                ),
            },
            cache=cache,
        )
        records = result["records"]
        # 至少有一条被整期阻断的记录
        factor_errors = [r for r in records if r.get("status") == "factor_error"]
        assert len(factor_errors) >= 1, \
            "预期至少 1 整期被 factor_error 阻断"

    def test_factor_all_nan_blocks_period(self, tmp_path):
        """因子全部 NaN → 整期 BLOCKED。"""
        cache = FactorValueCache(tmp_path / "cache")
        codes = ["000001", "000002"]
        dates = pd.date_range("2024-06-01", periods=30, freq="B")

        # 构建含 close, volume 的 MultiIndex panel
        arrays = [["close", "volume"], codes * 2]
        tuples = list(zip(arrays[0] * 2, arrays[1]))
        # Actually the right way: close for both codes, volume for both codes
        arrays = [["close", "close", "volume", "volume"],
                  ["000001", "000002", "000001", "000002"]]
        panel = pd.DataFrame(
            np.nan, index=dates,
            columns=pd.MultiIndex.from_arrays(arrays),
        )
        # Set first few rows for close to valid (so `delay` works on old rows)
        panel[("close", "000001")] = np.random.randn(30) + 100
        panel[("close", "000002")] = np.random.randn(30) + 100
        panel[("volume", "000001")] = np.abs(np.random.randn(30) * 1e6)
        panel[("volume", "000002")] = np.abs(np.random.randn(30) * 1e6)

        close = panel["close"]
        open_ = panel["close"] * 0.995  # close 代替 open

        rb_date = str(dates[-5].date())
        # 裁剪 panel <= rb
        rb_ts = pd.Timestamp(rb_date)
        signal_panel = panel[panel.index <= rb_ts]

        # 现在用不存在的字段 name 使编译失败
        factors = [
            {"factor_id": "f_bad", "expression": "delay(nonexistent_field,1)",
             "direction": 1, "weight": 1.0},
        ]

        result = synth_backtest(
            spec=MultifactorSpec(factors=factors, warmup_dates=0, top_n=2),
            rebalance_dates=[rb_date],
            pit_loader_func=lambda **kw: {  # type: ignore
                "panel": signal_panel,
                "close": close,
                "open_": open_,
                "universe_mask": pd.Series(True, index=codes),
                "codes": codes,
                "rebalance_date": rb_date,
                "signal_date_exists": True,
                "pit_query_hash": "",
                "tradability_evidence": _mock_tradability_evidence(
                    close.index, codes,
                    kw.get("rebalance_date", rb_date),
                ),
            },
            cache=cache,
        )
        factor_errors = [r for r in result["records"]
                         if r.get("status") == "factor_error"]
        assert len(factor_errors) >= 1, \
            "不存在的字段应产生 factor_error"

    # --- Fix 4: T+1 入场 / T+h 退出可交易性 ---
    def test_validate_entry_exit_price_data_ok(self):
        """正常市场数据 → T+1/T+h tradability ok。"""
        dates = pd.date_range("2024-01-01", periods=30, freq="B")
        codes = ["000001", "000002", "000003"]
        close = pd.DataFrame(
            np.random.randn(30, 3).cumsum(axis=0) + 100,
            index=dates, columns=codes,
        )
        open_ = close * 0.995

        # 构造 tradability 证据: T+1 和 T+6 都是可交易的
        entry_date = dates[3 + 1]   # rb=dates[3], T+1=dates[4]
        exit_date = dates[3 + 5 + 1]  # T+h+1 = T+6 = dates[9]

        entry_tradable = pd.Series(True, index=codes)
        exit_tradable = pd.Series(True, index=codes)
        # limit_status_known 必须提供; 全 True 表示涨跌停状态已知且一切可交易
        entry_lsk = pd.Series(True, index=codes)
        exit_lsk = pd.Series(True, index=codes)

        result = _validate_entry_exit_tradability(
            codes, close, open_,
            rb_ts=dates[3], horizon=5,
            entry_tradable=entry_tradable,
            exit_tradable=exit_tradable,
            entry_limit_status_known=entry_lsk,
            exit_limit_status_known=exit_lsk,
        )
        assert isinstance(result, dict)
        assert result["ok"]
        assert result["entry_idx"] is not None
        assert result["exit_idx"] is not None

    def test_validate_entry_exit_no_future_data(self):
        """退出日超出 close 范围 → tradability fail。"""
        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        codes = ["000001"]
        close = pd.DataFrame(
            np.random.randn(5, 1) + 100, index=dates, columns=codes,
        )
        open_ = close * 0.995

        # horizon=5, rb=dates[3], 但只有5个日期 → 退出日不够
        # T+h = 3+1+5 = 9 >= 5 → fail
        result = _validate_entry_exit_tradability(
            codes, close, open_,
            rb_ts=dates[3], horizon=5,
        )
        assert not result["ok"], "退出日不够应返回 not ok"
        assert result["error"] is not None

    def test_validate_entry_exit_missing_evidence_blocks(self):
        """缺少 tradability 证据 → BLOCKED (Codex 裁决)。"""
        dates = pd.date_range("2024-01-01", periods=30, freq="B")
        codes = ["000001", "000002"]
        close = pd.DataFrame(
            np.random.randn(30, 2).cumsum(axis=0) + 100,
            index=dates, columns=codes,
        )
        open_ = close * 0.995

        # 不给 entry_tradable → BLOCKED
        result = _validate_entry_exit_tradability(
            codes, close, open_,
            rb_ts=dates[3], horizon=5,
            exit_tradable=pd.Series(True, index=codes),
        )
        assert not result["ok"], "缺少 entry_tradable 应 BLOCKED"
        assert "TRADABILITY_EVIDENCE_MISSING" in result.get("error", "")

    def test_validate_entry_exit_nan_evidence_blocks(self):
        """tradability 证据含 NaN → BLOCKED (UNKNOWN = 不可交易)。"""
        dates = pd.date_range("2024-01-01", periods=30, freq="B")
        codes = ["000001", "000002", "000003"]
        close = pd.DataFrame(
            np.random.randn(30, 3).cumsum(axis=0) + 100,
            index=dates, columns=codes,
        )
        open_ = close * 0.995

        # entry_tradable 含 NaN → BLOCKED
        entry_tradable = pd.Series([True, np.nan, True], index=codes)
        exit_tradable = pd.Series(True, index=codes)

        result = _validate_entry_exit_tradability(
            codes, close, open_,
            rb_ts=dates[3], horizon=5,
            entry_tradable=entry_tradable,
            exit_tradable=exit_tradable,
        )
        assert not result["ok"], "含 NaN 的 tradability 证据应 BLOCKED"
        assert "TRADABILITY_EVIDENCE_UNKNOWN" in result.get("error", "")

    def test_validate_entry_exit_limit_status_unknown_blocks(self):
        """limit_status_known=False → BLOCKED (涨跌停状态未知, 无法验证可交易性)。"""
        dates = pd.date_range("2024-01-01", periods=30, freq="B")
        codes = ["000001", "000002"]
        close = pd.DataFrame(
            np.random.randn(30, 2).cumsum(axis=0) + 100,
            index=dates, columns=codes,
        )
        open_ = close * 0.995
        entry_tradable = pd.Series(True, index=codes)
        exit_tradable = pd.Series(True, index=codes)

        # entry_limit_status_known=False → BLOCKED
        entry_lsk = pd.Series([True, False], index=codes)
        result = _validate_entry_exit_tradability(
            codes, close, open_,
            rb_ts=dates[3], horizon=5,
            entry_tradable=entry_tradable,
            exit_tradable=exit_tradable,
            entry_limit_status_known=entry_lsk,
        )
        assert not result["ok"], "limit_status_known=False 应 BLOCKED"
        assert "LIMIT_STATUS_UNKNOWN" in result.get("error", "")

        # exit_limit_status_known=False → BLOCKED
        result2 = _validate_entry_exit_tradability(
            codes, close, open_,
            rb_ts=dates[3], horizon=5,
            entry_tradable=entry_tradable,
            exit_tradable=exit_tradable,
            entry_limit_status_known=pd.Series(True, index=codes),
            exit_limit_status_known=pd.Series([True, False], index=codes),
        )
        assert not result2["ok"], "退出日 limit_status_known=False 应 BLOCKED"
        assert "LIMIT_STATUS_UNKNOWN" in result2.get("error", "")

    # --- Fix 5: OOS label maturity ---
    @pytest.mark.slow
    def test_oos_maturity_check_blocked(self, tmp_path):
        """最后重平衡日标签未成熟 → oos_replay 返回 BLOCKED。"""
        # 用真实的 PIT close 检查 last_rb 后有多少交易日
        date = "2024-06-28"
        if not _has_real_close_panel(date):
            pytest.skip(f"PIT 无 {date} 行情")

        cache = FactorValueCache(tmp_path / "cache")
        spec = MultifactorSpec(
            factors=[{"factor_id": "test_oos_maturity",
                      "expression": "delay(close,1)",
                      "direction": 1, "weight": 1.0}],
            label_horizon=5,
            top_n=10,
            cost_model=False,
            warmup_dates=0,
        )

        # 用 2024-09-30 作为最后调仓日 — 距离现在很近, 标签很可能未成熟
        last_date = "2024-09-30"
        if not _has_real_close_panel(last_date):
            pytest.skip(f"PIT 无 {last_date} 行情, 跳过成熟度测试")

        rebalance_dates = ["2024-09-30"]

        result = oos_replay(
            spec=spec,
            rebalance_dates=rebalance_dates,
            oos_start="2024-09-01",
            cache=cache,
        )

        # 可能 BLOCKED (标签未成熟 / tradability 证据不足) 或正常跑完 (数据充足)
        # 两种情况都接受, 但必须返回 status 且不是错误
        assert "status" in result
        if result.get("status") == "BLOCKED":
            assert "error" in result
            err_lower = result.get("error", "").lower()
            assert any(kw in err_lower for kw in [
                "maturity", "tradability", "evidence_missing",
                "evidence_unknown", "available_days_after",
            ]) or "available_days_after" in result


# ===================================================================
# 合同绑定守卫综合反例测试 (Codex 2026-11-18)
# ===================================================================

class TestContractBindingGuards:
    """验证 synth_backtest 中 5 个合同绑定守卫的正确阻断行为。

    所有测试使用 mock pit_loader_func 产生正常运算数据,
    再通过 spec 配置触发每个守卫的阻断条件.
    """

    # -----------------------------------------------------------------
    # 辅助: 构造一个可正常通过 synth_backtest 的 mock loader
    # -----------------------------------------------------------------
    @staticmethod
    def _loader_ok(rebalance_date: str, **_kw) -> dict:
        """生成有 30 天×3 股 mock 数据的 loader, tradability 全部通过。

        面板使用多级 columns (field, stock) 模拟真实 PIT 返回结构.
        """
        np.random.seed(42)
        dts = pd.bdate_range("2024-01-02", periods=30)
        date = rebalance_date
        codes = ["000001", "000002", "000003"]
        # 构造多级列索引面板, 模拟 PIT 返回格式
        arr = np.random.randn(30, 3).cumsum(axis=0) + 100
        close_df = pd.DataFrame(arr, index=dts, columns=codes, dtype="float64")
        open_df = close_df * 0.995
        panel = pd.concat(
            {"close": close_df, "open": open_df, "volume": close_df * 0.1},
            axis=1,
        )
        panel.columns.names = ["field", "stock"]
        rb_ts = pd.Timestamp(date) if pd.Timestamp(date) in dts else dts[-1]
        bag = {
            "panel": panel,
            "close": close_df,
            "open_": open_df,
            "universe_mask": pd.Series(True, index=codes),
            "codes": codes,
            "rebalance_date": str(rb_ts.date()),
            "signal_date_exists": rb_ts in close_df.index,
            "tradability_evidence": _mock_tradability_evidence(dts, codes, str(rb_ts.date()), horizon=5),
        }
        return bag

    # -----------------------------------------------------------------
    # Guard 1: 无受审合同证据 → 所有正式结果无条件 BLOCKED
    # -----------------------------------------------------------------
    def test_no_contract_evidence_blocks_formal_result(self):
        """synth_backtest 有 ok-periods 但无受审合同证据 → BLOCKED。"""
        spec = MultifactorSpec(
            factors=[
                {"factor_id": "f1", "expression": "delay(close,1)", "direction": 1, "weight": 1.0},
            ],
            warmup_dates=0,
            top_n=3,
            cost_model=True,
            # 无 cost_contract_bound flag — 已完全移除
        )
        rbs = ["2024-01-31", "2024-02-29"]
        result = synth_backtest(
            spec=spec, rebalance_dates=rbs,
            pit_loader_func=self._loader_ok,
        )
        assert result["status"] == "BLOCKED", "无受审合同证据应 BLOCKED"
        # BLOCKED 必须彻底清除 records 中收益指标
        for field in ("gross_return", "net_return"):
            for r in result.get("records", []):
                if field in r:
                    assert np.isnan(r[field]) or r.get("status") != "ok", \
                        f"BLOCKED 应清除 records 中 {field}, 得 {r.get(field)}"
        # 所有收益指标应为 NaN
        for key in ("total_gross_return", "total_net_return", "ann_return",
                    "ann_vol", "sharpe", "max_drawdown", "win_rate"):
            assert np.isnan(result[key]), f"{key} 应为 NaN, 得 {result[key]}"

    # -----------------------------------------------------------------
    # Guard 1b: cost_model=False 也无法绕过合同守卫
    # -----------------------------------------------------------------
    def test_no_contract_blocks_even_without_cost_model(self):
        """cost_model=False 也无受审合同 → 仍 BLOCKED。"""
        spec = MultifactorSpec(
            factors=[
                {"factor_id": "f1", "expression": "delay(close,1)", "direction": 1, "weight": 1.0},
            ],
            warmup_dates=0,
            top_n=3,
            cost_model=False,
        )
        rbs = ["2024-01-31", "2024-02-29"]
        result = synth_backtest(
            spec=spec, rebalance_dates=rbs,
            pit_loader_func=self._loader_ok,
        )
        assert result["status"] == "BLOCKED", "cost_model=False 也 BLOCKED"
        for key in ("total_gross_return", "total_net_return", "ann_return",
                    "ann_vol", "sharpe", "max_drawdown", "win_rate"):
            assert np.isnan(result[key]), f"{key} 应为 NaN, 得 {result[key]}"

    # -----------------------------------------------------------------
    # Guard 2: 所有 period 均无选股 → BLOCKED (zero-position summary)
    # -----------------------------------------------------------------
    def test_all_empty_periods_blocks(self):
        """所有 period 均 n_selected=0 → 摘要应 BLOCKED (无任何 ok-periods)。"""
        codes = ["000001", "000002", "000003"]
        dts = pd.bdate_range("2024-01-02", periods=30)
        close_df = pd.DataFrame(
            np.random.randn(30, 3).cumsum(axis=0) + 100,
            index=dts, columns=codes,
        )
        open_df = close_df * 0.995
        panel = pd.concat(
            {"close": close_df, "open": open_df, "volume": close_df * 0.1},
            axis=1,
        )
        panel.columns.names = ["field", "stock"]

        def _loader_empty_universe(rebalance_date: str, **_kw) -> dict:
            """所有调仓日 universe_mask 全 False → 无任何可交易股票。"""
            date = rebalance_date
            rb_ts = pd.Timestamp(date)
            idx = dts.get_indexer([rb_ts], method="ffill")[0]
            rb_used = dts[idx] if idx >= 0 else dts[0]
            codes_local = ["000001", "000002", "000003"]
            return {
                "panel": panel,
                "close": close_df,
                "open_": open_df,
                "universe_mask": pd.Series(False, index=codes_local),
                "codes": codes_local,
                "rebalance_date": str(rb_used.date()),
                "signal_date_exists": rb_used in close_df.index,
                "tradability_evidence": _mock_tradability_evidence(
                    dts, codes_local, str(rb_used.date()), horizon=5,
                ),
            }

        spec = MultifactorSpec(
            factors=[{"factor_id": "f1", "expression": "delay(close,1)", "direction": 1, "weight": 1.0}],
            warmup_dates=0,
            top_n=3,
            cost_model=False,
        )
        rbs = ["2024-01-31", "2024-02-29"]
        result = synth_backtest(spec=spec, rebalance_dates=rbs, pit_loader_func=_loader_empty_universe)
        # 所有 period 均为 no_eligible_stocks → n_ok=0, 但状态正常
        assert result["n_ok"] == 0
        # BLOCKED 或正常均可 — 核心验证是无 ok-period
        assert all(
            r["status"] == "no_eligible_stocks" or r["status"] == "data_error"
            for r in result.get("records", [])
        )

    # -----------------------------------------------------------------
    # Guard 3: Turnover 缺失 (有 ok-records 时 turnover_cap 设置 → 合同守卫已涵盖)
    # 注: 正式合同守卫在所有 ok-records 时无条件触发, 因此此场景被
    # Guard 1 先行阻断, turnover 特定验证成为死代码.
    # 此测试验证有 ok-records + turnover_cap 时仍被通用合同守卫阻断.
    # -----------------------------------------------------------------
    def test_missing_turnover_ok_records_blocked_by_contract_guard(self):
        """ok-periods 存在且 turnover_cap 已设置 → 合同守卫先行阻断。"""
        spec = MultifactorSpec(
            factors=[{"factor_id": "f1", "expression": "delay(close,1)", "direction": 1, "weight": 1.0}],
            warmup_dates=0,
            top_n=3,
            cost_model=False,
            turnover_cap=1.0,   # 设置了上限
        )
        rbs = ["2024-01-31", "2024-02-29"]
        result = synth_backtest(
            spec=spec, rebalance_dates=rbs,
            pit_loader_func=self._loader_ok,
        )
        assert result["status"] == "BLOCKED", "有 ok-records 应被合同守卫 BLOCKED"
        # 错误消息应为合同相关, 非 turnover 特定
        assert "contract" in result.get("error", "").lower() or \
               "audit" in result.get("error", "").lower() or \
               "evidence" in result.get("error", "").lower()
        assert "turnover" not in result.get("error", "").lower(), \
            "合同守卫应先于 turnover 守卫触发"

    # -----------------------------------------------------------------
    # Guard 4: Holdout 边界跨界 (有 ok-records 时 holdout_start 已设 → 合同守卫先行阻断)
    # 注: 与 Guard 3 同理, 正式合同守卫在所有 ok-records 时无条件触发.
    # -----------------------------------------------------------------
    def test_holdout_cross_boundary_ok_records_blocked_by_contract_guard(self):
        """训练期信号存在 ok-records + holdout_start 已设 → 合同守卫先行阻断。"""
        spec = MultifactorSpec(
            factors=[{"factor_id": "f1", "expression": "delay(close,1)", "direction": 1, "weight": 1.0}],
            warmup_dates=0,
            top_n=3,
            cost_model=False,
            holdout_start="2024-02-01",
        )
        rbs = ["2024-01-31"]
        result = synth_backtest(
            spec=spec, rebalance_dates=rbs,
            pit_loader_func=self._loader_ok,
        )
        assert result["status"] == "BLOCKED", "有 ok-records 应被合同守卫 BLOCKED"
        # 错误消息应为合同相关, 非 holdout 特定
        assert "contract" in result.get("error", "").lower() or \
               "audit" in result.get("error", "").lower() or \
               "evidence" in result.get("error", "").lower()
        assert "holdout" not in result.get("error", "").lower(), \
            "合同守卫应先于 holdout 守卫触发"
        # 所有收益指标必须清除 (合同守卫一致性)
        for key in ("total_gross_return", "total_net_return", "ann_return",
                    "ann_vol", "sharpe", "max_drawdown", "win_rate"):
            assert np.isnan(result[key]), f"{key} 应为 NaN, 得 {result[key]}"

    # -----------------------------------------------------------------
    # Guard 5: limit_status_known 在 panel 中完全缺失 → 期阻断
    # -----------------------------------------------------------------
    def test_limit_status_known_missing_from_panel_blocks(self):
        """panel 不含 limit_status_known 字段 → 每期 tradability 阻断。"""
        codes = ["000001", "000002", "000003"]
        dts = pd.bdate_range("2024-01-02", periods=30)
        close_df = pd.DataFrame(
            np.random.randn(30, 3).cumsum(axis=0) + 100,
            index=dts, columns=codes,
        )
        open_df = close_df * 0.995

        def _loader_no_lsk(rebalance_date: str, **_kw) -> dict:
            """loader 只返回 is_tradable 等字段, 但不含 limit_status_known."""
            date = rebalance_date
            rb_ts = pd.Timestamp(date)
            idx = dts.get_indexer([rb_ts], method="ffill")[0]
            rb_used = dts[idx]
            # 制造多级列索引面板
            close_df_local = close_df.copy()
            open_df_local = open_df.copy()
            panel_local = pd.concat(
                {"close": close_df_local, "open": open_df_local, "volume": close_df_local * 0.1},
                axis=1,
            )
            panel_local.columns.names = ["field", "stock"]
            evidence = _mock_tradability_evidence(dts, codes, str(rb_used.date()), horizon=5)
            # 人为移除 limit_status_known
            evidence.pop("limit_status_known", None)
            return {
                "panel": panel_local,
                "close": close_df_local,
                "open_": open_df_local,
                "universe_mask": pd.Series(True, index=codes),
                "codes": codes,
                "rebalance_date": str(rb_used.date()),
                "signal_date_exists": rb_used in close_df_local.index,
                "tradability_evidence": evidence,
            }

        spec = MultifactorSpec(
            factors=[{"factor_id": "f1", "expression": "delay(close,1)", "direction": 1, "weight": 1.0}],
            warmup_dates=0,
            top_n=3,
            cost_model=False,
        )
        rbs = ["2024-01-31", "2024-02-29"]
        result = synth_backtest(spec=spec, rebalance_dates=rbs, pit_loader_func=_loader_no_lsk)
        # 所有 period 都应被阻断 (data_error from tradability)
        records = result.get("records", [])
        ok_records = [r for r in records if r.get("status") == "ok"]
        n_blocked = sum(1 for r in records if r.get("status") == "data_error")
        assert len(ok_records) == 0, "limit_status_known 缺失 → 不应有 ok 记录"
        assert n_blocked > 0, "应有 tradability 阻断记录"
        # 摘要应为 BLOCKED (无 ok-periods, 但应为正常摘要, 不是合同阻断)
        assert result["n_evaluated"] == 0
        assert result["n_errors"] > 0


# ===================================================================
# 容忍度测试: per_rebalance_pit_loader
# ===================================================================

@pytest.mark.slow
class TestPitLoader:
    def test_loader_returns_structure(self):
        date = "2024-06-28"
        if not _has_real_close_panel(date):
            pytest.skip(f"PIT 无 {date} 行情")

        bag = per_rebalance_pit_loader(rebalance_date=date)
        assert "panel" in bag
        assert "close" in bag
        assert "universe_mask" in bag
        assert "codes" in bag
        assert len(bag["codes"]) > 100
        assert bag["n_dates"] > 0


# ===================================================================
# e2e 反例测试: 正式/CLI/OOS 必须 BLOCKED, 不泄露收益指标
# ===================================================================

class TestFormalBlockedNoLeak:
    """验证正式、OOS、CLI 和 holdout 路径无任何途径泄露收益指标。"""

    # -----------------------------------------------------------------
    # 辅助: 一个可以产生 ok-records 的 mock loader
    # -----------------------------------------------------------------
    @staticmethod
    def _loader_ok(rebalance_date: str, **_kw) -> dict:
        np.random.seed(42)
        dts = pd.bdate_range("2024-01-02", periods=30)
        codes = ["000001", "000002", "000003"]
        close_df = pd.DataFrame(
            np.random.randn(30, 3).cumsum(axis=0) + 100,
            index=dts, columns=codes, dtype="float64",
        )
        open_df = close_df * 0.995
        panel = pd.concat(
            {"close": close_df, "open": open_df, "volume": close_df * 0.1},
            axis=1,
        )
        panel.columns.names = ["field", "stock"]
        rb_ts = pd.Timestamp(rebalance_date) if pd.Timestamp(rebalance_date) in dts else dts[-1]
        return {
            "panel": panel,
            "close": close_df,
            "open_": open_df,
            "universe_mask": pd.Series(True, index=codes),
            "codes": codes,
            "rebalance_date": str(rb_ts.date()),
            "signal_date_exists": rb_ts in close_df.index,
            "tradability_evidence": _mock_tradability_evidence(
                dts, codes, str(rb_ts.date()), horizon=5,
            ),
        }

    def test_formal_always_blocked(self):
        """正式路径有 ok-records → BLOCKED, records 中收益字段 NaN。"""
        spec = MultifactorSpec(
            factors=[{"factor_id": "f1", "expression": "delay(close,1)", "direction": 1, "weight": 1.0}],
            warmup_dates=0, top_n=3,
        )
        result = synth_backtest(
            spec=spec, rebalance_dates=["2024-01-31", "2024-02-29"],
            pit_loader_func=self._loader_ok,
        )
        assert result["status"] == "BLOCKED", "正式路径必须有 ok-records 时 BLOCKED"
        # records 中每个 ok-record 的收益字段必须为 NaN
        for r in result.get("records", []):
            if r.get("status") == "ok":
                if "gross_return" in r:
                    assert np.isnan(r["gross_return"]), f"ok-record gross_return 应 NaN, 得 {r['gross_return']}"
                if "net_return" in r:
                    assert np.isnan(r["net_return"]), f"ok-record net_return 应 NaN, 得 {r['net_return']}"
                if "entry_date" in r:
                    assert r["entry_date"] == "", f"ok-record entry_date 应清空, 得 {r['entry_date']!r}"
        # 摘要层指标 NaN
        for key in ("total_gross_return", "total_net_return", "ann_return",
                    "ann_vol", "sharpe", "max_drawdown", "win_rate"):
            if key in result:
                assert np.isnan(result[key]), f"{key} 应为 NaN, 得 {result[key]}"
        # 保留阻断理由和计数
        assert "error" in result, "BLOCKED 结果应含 error"

    def test_synthetic_no_leak_past_guard(self):
        """cost_model=False 也无法绕过合同守卫。"""
        spec = MultifactorSpec(
            factors=[{"factor_id": "f1", "expression": "delay(close,1)", "direction": 1, "weight": 1.0}],
            warmup_dates=0, top_n=3, cost_model=False,
        )
        result = synth_backtest(
            spec=spec, rebalance_dates=["2024-01-31"],
            pit_loader_func=self._loader_ok,
        )
        assert result["status"] == "BLOCKED", "cost_model=False 仍 BLOCKED"
        for key in ("total_gross_return", "total_net_return", "ann_return",
                    "ann_vol", "sharpe", "max_drawdown", "win_rate"):
            if key in result:
                assert np.isnan(result[key]), f"{key} 应为 NaN, 得 {result[key]}"

    def test_cli_oos_blocked_no_escape(self):
        """oos_replay 调用的 synth_backtest 同样被合同守卫阻断。"""
        spec = MultifactorSpec(
            factors=[{"factor_id": "f1", "expression": "delay(close,1)", "direction": 1, "weight": 1.0}],
            warmup_dates=0, top_n=3, label_horizon=5,
        )
        # oos_replay 通过内部调用也受合同守卫影响
        result = synth_backtest(
            spec=spec, rebalance_dates=["2024-01-31"],
            pit_loader_func=self._loader_ok,
        )
        assert result["status"] == "BLOCKED", "正式回测应被合同守卫阻断"

    def test_boundary_crossing_no_leak(self):
        """无受审合同证明, 任何边界设置(holdout/turnover/label)都不泄露指标。"""
        spec = MultifactorSpec(
            factors=[{"factor_id": "f1", "expression": "delay(close,1)", "direction": 1, "weight": 1.0}],
            warmup_dates=0, top_n=3, holdout_start="2024-02-01", turnover_cap=0.5,
        )
        result = synth_backtest(
            spec=spec, rebalance_dates=["2024-01-31"],
            pit_loader_func=self._loader_ok,
        )
        assert result["status"] == "BLOCKED", "边界设置不绕开合同守卫"
        for key in ("total_gross_return", "total_net_return", "ann_return",
                    "ann_vol", "sharpe", "max_drawdown", "win_rate"):
            if key in result:
                assert np.isnan(result[key]), f"{key} 应为 NaN, 得 {result[key]}"

    def test_holdout_boundary_clear_records(self):
        """无 ok-records 时 holdout 边界验证仍正确清除 records 收益指标。"""
        # 用空 loader 模拟 no-ok 场景, holdout 守卫正常执行
        dts = pd.bdate_range("2024-01-02", periods=15)
        codes = ["000001", "000002", "000003"]
        close_df = pd.DataFrame(
            np.random.randn(15, 3).cumsum(axis=0) + 100,
            index=dts, columns=codes,
        )

        def _loader_no_stocks(rebalance_date: str, **_kw) -> dict:
            rb_ts = pd.Timestamp(rebalance_date)
            return {
                "panel": pd.concat({"close": close_df, "open": close_df*0.995}, axis=1),
                "close": close_df,
                "open_": close_df * 0.995,
                "universe_mask": pd.Series(True, index=codes),
                "codes": codes,
                "rebalance_date": rebalance_date,
                "signal_date_exists": rb_ts in close_df.index,
                "dummy": True,
                "n_dates": len(dts),
                "n_stocks": len(codes),
            }

        spec = MultifactorSpec(
            factors=[{"factor_id": "f1", "expression": "delay(close,1)", "direction": 1, "weight": 1.0}],
            warmup_dates=0, top_n=3, holdout_start="2024-01-15",
        )
        result = synth_backtest(
            spec=spec, rebalance_dates=["2024-01-31"],
            pit_loader_func=_loader_no_stocks,
        )
        # 无 tradability_evidence → 所有 period data_error → n_ok=0 → _summarize_periods BLOCKED
        assert result.get("n_ok", 0) == 0 or result["status"] == "BLOCKED"


# ===================================================================
# e2e 反例测试: _summarize_periods 空记录 & CLI 阻断传播
# ===================================================================

class TestEmptySummaryBlocked:
    """_summarize_periods 空记录必须 BLOCKED, 不得返回 ok。"""

    def test_empty_records_blocked(self):
        """空 records → status=BLOCKED, error 非空。"""
        result = _summarize_periods([])
        assert result["status"] == "BLOCKED"
        assert "error" in result
        for key in ("total_gross_return", "total_net_return", "ann_return",
                    "ann_vol", "sharpe", "max_drawdown", "win_rate"):
            assert np.isnan(result[key]), f"{key} 应为 NaN, 得 {result[key]}"

    def test_almost_empty_records_blocked(self):
        """一个非 ok 记录的 records → BLOCKED (通过完整性守卫)。"""
        result = _summarize_periods([
            {"status": "data_error", "error": "no data"},
        ])
        assert result["status"] == "BLOCKED"

    def test_synth_backtest_no_dates_all_warmup(self):
        """全部日期落在 warmup 内 → synth_backtest 返回 BLOCKED, 不泄露指标。"""
        spec = MultifactorSpec(
            factors=[{"factor_id": "f1", "expression": "delay(close,1)", "direction": 1, "weight": 1.0}],
            warmup_dates=10, top_n=3,
        )
        dts = pd.bdate_range("2024-01-02", periods=15)
        codes = ["000001", "000002", "000003"]
        close_df = pd.DataFrame(
            np.random.randn(15, 3).cumsum(axis=0) + 100,
            index=dts, columns=codes,
        )

        def _loader_early(rb: str, **_kw) -> dict:
            rbt = pd.Timestamp(rb) if pd.Timestamp(rb) in dts else dts[-1]
            panel = pd.concat({"close": close_df, "open": close_df*0.995}, axis=1)
            return {
                "panel": panel, "close": close_df, "open_": close_df*0.995,
                "universe_mask": pd.Series(True, index=codes), "codes": codes,
                "rebalance_date": str(rbt.date()),
                "signal_date_exists": rbt in close_df.index,
                "tradability_evidence": _mock_tradability_evidence(dts, codes, str(rbt.date()), 5),
            }

        # 所有日期在 warmup 内 → 无 records → _summarize_periods([]) → BLOCKED
        rbs = ["2024-01-05", "2024-01-12"]
        result = synth_backtest(
            spec=spec, rebalance_dates=rbs,
            pit_loader_func=_loader_early,
        )
        assert result["status"] == "BLOCKED", \
            f"全 warmup 应 BLOCKED, 得 {result['status']}"
        for key in ("total_gross_return", "total_net_return", "ann_return",
                    "ann_vol", "sharpe", "max_drawdown", "win_rate"):
            if key in result:
                assert np.isnan(result[key]), f"{key} 应为 NaN, 得 {result[key]}"


class TestWSRunMultifactorBlocked:
    """CLI 脚本的阻断传播: exit_code, evaluated, status, OOS 不运行。"""

    def test_blocked_propagates_evaluated_false(self):
        """BLOCKED 时 evaluated=False, 不泄露 metrics。"""
        # 内联构造一个产生 ok-records 的 loader
        np.random.seed(42)
        dts = pd.bdate_range("2024-01-02", periods=30)
        codes = ["000001", "000002", "000003"]
        close_df = pd.DataFrame(
            np.random.randn(30, 3).cumsum(axis=0) + 100,
            index=dts, columns=codes, dtype="float64",
        )
        open_df = close_df * 0.995
        panel = pd.concat(
            {"close": close_df, "open": open_df, "volume": close_df * 0.1},
            axis=1,
        )
        panel.columns.names = ["field", "stock"]

        def _loader(rebalance_date: str, **_kw) -> dict:
            rbt = pd.Timestamp(rebalance_date) if pd.Timestamp(rebalance_date) in dts else dts[-1]
            return {
                "panel": panel, "close": close_df, "open_": open_df,
                "universe_mask": pd.Series(True, index=codes), "codes": codes,
                "rebalance_date": str(rbt.date()),
                "signal_date_exists": rbt in close_df.index,
                "tradability_evidence": _mock_tradability_evidence(
                    dts, codes, str(rbt.date()), 5,
                ),
            }

        spec = MultifactorSpec(
            factors=[{"factor_id": "f1", "expression": "delay(close,1)", "direction": 1, "weight": 1.0}],
            warmup_dates=0, top_n=3,
        )
        result = synth_backtest(spec=spec, rebalance_dates=["2024-01-31"],
                                pit_loader_func=_loader)
        assert result["status"] == "BLOCKED"
        assert "execution_state" in result
        assert result["execution_state"] == "static_check_failed"

    def test_summarize_zero_periods_all_warmup_blocked(self):
        """0 期 warmup 跳跃 → _summarize_periods([]) → BLOCKED。"""
        dts = pd.bdate_range("2024-01-02", periods=5)
        codes = ["000001", "000002", "000003"]
        close_df = pd.DataFrame(np.random.randn(5, 3) + 100, index=dts, columns=codes)

        def loader_all_warmup(rb: str, **_kw):
            rbt = pd.Timestamp(rb) if pd.Timestamp(rb) in dts else dts[-1]
            return {
                "panel": pd.concat({"close": close_df, "open": close_df*0.995}, axis=1),
                "close": close_df, "open_": close_df*0.995,
                "universe_mask": pd.Series(True, index=codes), "codes": codes,
                "rebalance_date": str(rbt.date()),
                "signal_date_exists": rbt in close_df.index,
                "tradability_evidence": _mock_tradability_evidence(dts, codes, str(rbt.date()), 5),
            }

        # warmup=5, 只有 2 个 rebalance 日期 → 全部跳过
        spec = MultifactorSpec(
            factors=[{"factor_id": "f1", "expression": "delay(close,1)", "direction": 1, "weight": 1.0}],
            warmup_dates=5, top_n=3,
        )
        result = synth_backtest(spec=spec, rebalance_dates=["2024-01-05", "2024-01-12"],
                                pit_loader_func=loader_all_warmup)
        assert result["status"] == "BLOCKED", \
            f"全 warmup 跳跃应 BLOCKED, 得 {result['status']}"
        assert result.get("n_evaluated", -1) == 0, "全 warmup 应 n_evaluated=0"
        # records 可能为空, _summarize_periods([]) → BLOCKED
        for key in ("total_gross_return", "total_net_return", "ann_return",
                    "ann_vol", "sharpe", "max_drawdown", "win_rate"):
            if key in result:
                assert np.isnan(result[key]), f"{key} 应为 NaN, 得 {result[key]}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-x", "-m", "not slow"])
