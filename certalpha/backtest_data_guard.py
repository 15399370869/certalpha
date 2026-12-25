"""Fail the whole backtest on missing required data; never publish a prefix."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd


class BacktestDataGapError(ValueError):
    def __init__(self, stage: str, reason: str, *, date=None, codes=(), field=None):
        self.details = {
            "stage": stage, "reason": reason,
            "date": str(date)[:10] if date is not None else None,
            "field": field, "codes": [str(c) for c in codes],
        }
        location = f"日期={self.details['date'] or '未知'}，字段={field or stage}"
        stocks = ",".join(self.details["codes"][:20]) or "未知"
        super().__init__(f"回测中断：数据缺口；{location}，股票={stocks}；{reason}")


def require_complete_backtest_inputs(panel, fwd, *, hold: int, expression: str = "",
                                     universe_mask=None, factor=None, missing_counts=None):
    """Check the effective PIT universe before any metric/queue writes.

    Labels in the final h rows are intentionally immature. Factor-wide initial
    warmup is allowed, but holes after the first evaluable row are failures.
    The mask must describe eligibility as of the signal date, never future labels.
    For an exploratory signal test only, pass a dict to count partial observations
    instead of requiring every component to have a quote and a mature label.
    The complete-portfolio checks stay independent.
    """
    if type(hold) is not int or hold <= 0:
        raise ValueError("hold must be a positive integer")
    if (not isinstance(fwd, pd.DataFrame) or not panel.index.equals(fwd.index)
            or not isinstance(fwd.index, pd.DatetimeIndex) or fwd.index.hasnans
            or fwd.index.has_duplicates or not fwd.index.is_monotonic_increasing
            or fwd.columns.has_duplicates):
        raise BacktestDataGapError("alignment", "面板与标签日期/股票轴无效或不一致")
    if len(fwd) <= hold:
        raise BacktestDataGapError("labels", "区间短于标签持有期，没有到期标签")
    if universe_mask is None and "universe_member" in panel.columns.get_level_values(0):
        universe_mask = panel["universe_member"]
    if universe_mask is None:
        active = pd.DataFrame(True, index=fwd.index, columns=fwd.columns)
    else:
        active = universe_mask.reindex(index=fwd.index, columns=fwd.columns)
        invalid = active.isna() | ~active.isin([True, False, 0, 1])
        _fail_first(invalid, "universe", "股票池成员状态缺失或不是布尔值", "universe_member")
        active = active.astype(bool)

    fields = {"open", "close"}
    if expression:
        # Existing DSL compilation owns syntax errors; this only discovers inputs.
        fields.update(n.id for n in ast.walk(ast.parse(expression, mode="eval"))
                      if isinstance(n, ast.Name) and n.id in panel.columns.get_level_values(0))
    for field in sorted(fields):
        if field not in panel.columns.get_level_values(0):
            raise BacktestDataGapError("market_data", "回测所需行情字段不存在", field=field)
        values = panel[field].reindex(index=fwd.index, columns=fwd.columns)
        missing = active & ~np.isfinite(values)
        if missing_counts is None or not (active & np.isfinite(values)).to_numpy().any():
            _fail_first(missing, "market_data", "所需行情为空或非有限值", field)
        else:
            missing_counts[field] = int(missing.to_numpy().sum())

    mature = active.iloc[:-hold]
    labels = fwd.iloc[:-hold]
    if missing_counts is None or not (mature & np.isfinite(labels)).to_numpy().any():
        _fail_first(mature & ~np.isfinite(labels), "labels", "到期收益标签缺失或非有限值", "forward_return")
    else:
        missing_counts["forward_return"] = int((mature & ~np.isfinite(labels)).to_numpy().sum())
    _fail_first(mature & (labels < -1), "labels", "收益标签小于 -100%，原始价格或标签计算异常", "forward_return")
    if factor is not None:
        if not isinstance(factor, pd.DataFrame) or not factor.index.equals(fwd.index) or not factor.columns.equals(fwd.columns):
            raise BacktestDataGapError("factor", "因子输出与标签日期/股票轴不一致")
        finite = np.isfinite(factor.iloc[:-hold])
        started = (finite & mature).any(axis=1).cummax()
        if not started.any():
            raise BacktestDataGapError("factor", "预热后仍没有可评价信号")
        _fail_first((mature & ~finite).loc[started], "factor", "预热后的池内因子值缺失或非有限值", "factor")


def _fail_first(bad, stage, reason, field):
    affected = bad.any(axis=1)
    if affected.any():
        day = affected.index[affected.to_numpy().nonzero()[0][0]]
        raise BacktestDataGapError(stage, reason, date=day,
                                   codes=bad.columns[bad.loc[day]], field=field)


def require_execution_evidence(result):
    if result.get("status") != "COMPUTED":
        raise BacktestDataGapError("portfolio_execution", result.get("reason") or "缺少完整成交回测所需证据")


def write_data_gap_failure(exc: BacktestDataGapError, workdir) -> dict:
    """Durable error artifact plus machine-readable failure; no success metrics."""
    result = {
        "status": "failed", "execution_state": "data_error", "evaluated": False,
        "error_class": "BACKTEST_DATA_GAP", "reason": str(exc),
        "data_gap": exc.details, "metrics": {}, "series": {},
        "chart_error": str(exc), "chart": {"status": "FAILED", "error": str(exc)},
    }
    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "data_gap_error.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
