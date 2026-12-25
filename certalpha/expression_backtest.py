# -*- coding: utf-8 -*-
"""表达式区间回测：直接输入因子表达式、股票池、区间与资金，输出净值/回撤。

每次研究回测单独保存订单与成交账本，不修改模拟账户，结果仅供研究参考。
成交模型：T 日收盘出信号，T+1 起按等权持有到下一个调仓日；成本按买卖双边
佣金 0.03%、卖出印花税 0.05% 计，不计滑点与冲击成本。
"""
from __future__ import annotations

import json
import re
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .expression_close_ledger import ENGINE_VERSION, LEGACY_VERSION, simulate

ROOT = Path(__file__).resolve().parents[1] / "certalpha_runs" / "expression_backtests"
POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="expr-backtest")

UNIVERSES = {"hs300": "沪深300", "a500": "中证A500", "zz1000": "中证1000"}
LEGACY_NOTICE = '旧引擎曲线，曾提前计入成交前涨跌，且摘要可能遗漏首笔佣金。仅供历史对照。'


def _write(path: Path, payload: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, default=str),
                   encoding="utf-8")
    tmp.replace(path)
    return payload


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(body: dict) -> dict:
    raw = body.get("factors")
    if raw is None:
        exprs = [x for x in str(body.get("expressions", "")).splitlines() if x.strip()]
        weights = [x for x in str(body.get("weights", "")).splitlines() if x.strip()]
        raw = [{"expression": e, "weight": weights[i] if i < len(weights) else 1}
               for i, e in enumerate(exprs)]
    if not isinstance(raw, list) or not 1 <= len(raw) <= 10:
        raise ValueError("需要 1—10 个因子表达式")
    factors = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("因子格式应为 {expression, weight}")
        expr = str(item.get("expression", "")).strip()
        if not expr or len(expr) > 2000:
            raise ValueError("因子表达式为空或过长")
        try:
            weight = float(item.get("weight", 1))
        except (TypeError, ValueError):
            raise ValueError("权重必须是数字")
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError("权重必须为正数")
        factors.append({"expression": expr, "weight": weight})
    total = sum(f["weight"] for f in factors)
    for f in factors:
        f["weight"] = f["weight"] / total

    universe = str(body.get("universe", "hs300"))
    if universe not in UNIVERSES:
        raise ValueError("股票池仅支持 hs300 / a500 / zz1000")
    start = pd.Timestamp(body.get("start"))
    end = pd.Timestamp(body.get("end"))
    today = pd.Timestamp(datetime.now().date())
    if start >= end:
        raise ValueError("开始日期应早于结束日期")
    if end > today:
        raise ValueError("结束日期不能晚于今天")
    if (end - start).days > 3650:
        raise ValueError("区间不超过 10 年")
    top = int(body.get("top_n", 30))
    hold = int(body.get("rebalance_days", 5))
    capital = float(body.get("capital_cny", 1000000))
    if not 1 <= top <= 100:
        raise ValueError("持股数应在 1—100")
    if not 1 <= hold <= 60:
        raise ValueError("调仓间隔应在 1—60 个交易日")
    if not np.isfinite(capital) or not 10000 <= capital <= 1e9:
        raise ValueError("账户资金应在 1 万—10 亿")
    return {"factors": factors, "universe": universe,
            "start": str(start.date()), "end": str(end.date()),
            "top_n": top, "rebalance_days": hold, "capital_cny": capital}


def start_job(body: dict) -> dict:
    cfg = normalize(body)
    ROOT.mkdir(parents=True, exist_ok=True)
    ident = "bt_" + uuid.uuid4().hex[:16]
    p = ROOT / ident
    p.mkdir()
    _write(p / "request.json", cfg)
    _write(p / "status.json", {"id": ident, "status": "RUNNING", "stage": "排队中",
                               "started_at": datetime.now().isoformat()})
    POOL.submit(_run, p, cfg)
    return {"id": ident, "status": "RUNNING"}


def _stage(p: Path, stage: str) -> None:
    status = _read(p / "status.json")
    status.update(stage=stage)
    _write(p / "status.json", status)


def _metrics(daily: list, summary: dict) -> dict:
    if not daily:
        return {}
    eq = pd.Series([float(r["equity"]) for r in daily],
                   index=pd.to_datetime([r["date"] for r in daily])).sort_index()
    ret = eq.pct_change().dropna()
    initial = float(summary["capital_cny"])
    total = float(eq.iloc[-1] / initial - 1)
    n = len(eq)
    annual = float((1 + total) ** (252 / n) - 1) if n else None
    drawdown = eq / eq.cummax().clip(lower=initial) - 1
    sharpe = float(ret.mean() / ret.std() * np.sqrt(252)) if len(ret) > 1 and ret.std() > 0 else None
    return {
        "net_return": total,
        "annualized": annual,
        "max_drawdown": float(drawdown.min()),
        "sharpe": sharpe,
        "days": n,
        "final_equity": float(eq.iloc[-1]),
        "turnover": summary.get("turnover"),
        "commission": summary.get("commission"),
        "stamp_tax": summary.get("stamp_tax"),
        "unfilled_weight": summary.get("unfilled_weight"),
    }


def _run(p: Path, cfg: dict) -> None:
    try:
        from .paper_trading import signal
        from .pit_data import get_panel
        from .portfolio_execution import REQUIRED_FIELDS

        start = pd.Timestamp(cfg["start"])
        end = pd.Timestamp(cfg["end"])
        _stage(p, "加载行情面板")
        data = get_panel(fields=sorted(REQUIRED_FIELDS | {"limit_status_known", "is_limit_up", "is_limit_down"}),
                         universe=cfg["universe"],
                         start=str((start - pd.Timedelta(days=550)).date()),
                         end=str(end.date()),
                         asof_rule="after_close", adjustment="csmar_total_return",
                         availability_lag=0)
        panel = data.data
        dates = panel.index[(panel.index >= start) & (panel.index <= end)]
        if len(dates) < 2:
            raise ValueError("所选区间内少于两个有行情的交易日")

        _stage(p, "计算因子得分")
        scores = signal(panel, cfg["factors"])
        close = panel["close"].astype(float)
        warmup = ((60 + cfg["rebalance_days"] - 1) // cfg["rebalance_days"]) * cfg["rebalance_days"]
        first = panel.index.get_loc(dates[0])
        if first < warmup:
            raise ValueError("开始日期前的预热交易日不足，请把开始日期往后调")

        _stage(p, "执行组合模拟")
        window = panel.loc[dates]
        available = (window["has_market_row"].eq(True) & window["is_listed"].eq(True)
                     & window["is_suspended"].eq(False) & window["limit_status_known"].eq(True)
                     & window["volume"].gt(0))
        daily, summary, ledger = simulate(close.loc[dates], scores.loc[dates], cfg,
            buy_ok=available & window["is_limit_up"].eq(False),
            sell_ok=available & window["is_limit_down"].eq(False))
        _write(p / "ledger.json", ledger)
        result = {
            "status": "COMPLETED",
            "engine_version": ENGINE_VERSION,
            "ledger_file": "ledger.json",
            "data_contract": {k: data.metadata.get(k) for k in
                              ("query_hash", "contract_hash", "pit_data_version", "source")},
            "config": cfg,
            "metrics": _metrics(daily, summary),
            "daily": daily,
            "summary": summary,
            "n_days": len(daily),
            "date_start": daily[0]["date"] if daily else None,
            "date_end": daily[-1]["date"] if daily else None,
            "claim": "v2 研究用区间回测。T 收盘出信号，T+1 收盘结算旧仓后调仓，当日未成交部分取消。停牌、缺行情或涨跌停状态未知禁止成交，收盘涨停禁买、跌停禁卖。使用复权价格、可分割仓位，成本含双边佣金 0.03% 与卖出印花税 0.05%，不计滑点，不含样本外认证与容量保证。",
        }
        _write(p / "result.json", result)
        _write(p / "status.json", {"id": p.name, "status": "COMPLETED",
                                   "stage": "完成", "finished_at": datetime.now().isoformat()})
    except Exception as exc:  # noqa: BLE001
        _write(p / "status.json", {"id": p.name, "status": "FAILED",
                                   "stage": "失败", "error": str(exc),
                                   "finished_at": datetime.now().isoformat(),
                                   "trace": traceback.format_exc()[-2000:]})


def get_job(ident: str) -> dict:
    if not re.fullmatch(r"bt_[a-f0-9]{16}", str(ident)):
        raise ValueError("无效回测编号")
    p = ROOT / ident
    if not p.is_dir():
        raise ValueError("回测不存在")
    status = _read(p / "status.json")
    if status.get("status") == "COMPLETED" and (p / "result.json").is_file():
        result = _read(p / "result.json")
        if not result.get("engine_version") and result.get("summary", {}).get("engine") == "fast_expression_sim":
            result["engine_version"] = LEGACY_VERSION
            result["claim"] = LEGACY_NOTICE + result.get("claim", "")
        return result
    return status
