# -*- coding: utf-8 -*-
"""第三批（审计 P0-04..P0-07 / P1-10 / P2-03）执行账务回归 — 手算合成用例。

纪律：零生产数据、零文件写、禁 monkeypatch；每条断言均手算可复现。

A1  2:1 拆股：总成本基数**不变**（股数 ×2、每股成本 ÷2）；现金不变；恒等式 0
A2  1:3 拆股：非整股 ⇒ E004_UNIT（fail-closed）
A3  未持仓股票分红/拆股：零数量 no-op（不崩、现金/持仓不变、行动仍入审计序列）
A4  同日分红+拆股：现金 +qty×每股；股数 ×2；总基数不变
A5  recompute_account 带拆股：按 corp_actions_applied 重放（不再 E018），现金/持仓恒等
A6  权益序列含**执行前初始行**：单执行日不再 E018，n_days=1，首日收益可见
A7  首日大额成本：首日收益必须体现当日费用（不被吞进起点）
A8  跨日订单+公司行动：两日序列恒等 0，拆股与期满订单并存
A9  停牌双源冲突（raw bar vs instrument state）⇒ E028_SUSPENSION_CONFLICT
A10 佣金瀑布分解与 half-up 佣金一致（不再把舍入差误记成「最低佣金补足」）
A11 outer_real 报告缺执行前初始估值点 ⇒ E002 fail-closed（修复不是可选开关）
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from certalpha import execution_schema as s                        # noqa: E402
from certalpha.execution_core import run_day                        # noqa: E402
from certalpha.execution_metrics import perf_stats, recompute_account, waterfall  # noqa: E402
from certalpha.execution_rates import default_stamp_calendar        # noqa: E402

CAL = default_stamp_calendar()
results = []


def check(name, ok):
    results.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name)


def _rec(cls, **kw):
    return cls.from_record(kw)


def _bar(d, inst, o, h, l, c, vol, limit_up=None, limit_down=None, suspended=None):
    kw = dict(date=d, instrument=inst, open=o, high=h, low=l, close=c,
              volume=vol, amount=round(c * vol, 2))
    if limit_up is not None:
        kw["limit_up"] = limit_up
    if limit_down is not None:
        kw["limit_down"] = limit_down
    if suspended is not None:
        kw["is_suspended"] = suspended
    return _rec(s.MarketBar, **kw)


def _state(d, inst, listing=date(2020, 1, 1), st=False, suspended=False):
    return _rec(s.InstrumentState, date=d, instrument=inst, listed=True, st=st,
                suspended=suspended, board="MAIN", lot_size=100, currency="CNY",
                listing_date=listing)


def _liq(sd, inst, adv=1e8, sigma=0.02, hist=100):
    return s.LiquiditySnapshot(instrument=inst, asof_date=sd, adv20_cny=adv,
                               sigma20=sigma, history_days=hist)


def _sig(sd, inst, score):
    return _rec(s.SignalRow, date=sd, instrument=inst, score=score,
                model_id="m", fold_id="f1", prediction_hash=f"ph-{inst}")


P_FEE = _rec(s.ExecutionPolicy, **{**s.DEFAULT_POLICY_VALUES,
                                   "top_percentile": 1.0, "slippage_bps": 0.0, "impact_k": 0.0})


def _run(kw):
    base = dict(policy=P_FEE, calendar=CAL, prior_orders=(), actions=(), signals=(),
                bars_signal={}, bars_exec={}, states_exec={}, liquidity={})
    base.update(kw)
    return run_day(**base)


SD, DAY = date(2023, 8, 4), date(2023, 8, 7)
BASE = dict(
    signal_date=SD, exec_date=DAY, signals=(),
    prior=_rec(s.PortfolioState, asof_date=SD, cash_cents=1_000_000,
               positions={"X": 1000}, cost_basis_cents={"X": 800_000}),
    bars_signal={"X": _bar(SD, "X", 10.0, 10.1, 9.9, 10.0, 1000)},
)


def _div(inst="X", per=50):
    return [_rec(s.CorporateAction, ex_date=DAY, instrument=inst,
                 kind="CASH_DIVIDEND", per_share_cents=per)]


def _split(num, den, inst="X"):
    return [_rec(s.CorporateAction, ex_date=DAY, instrument=inst,
                 kind="SPLIT", split_num=num, split_den=den)]


# ── A1 2:1 拆股：总基数不变 ─────────────────────────────────────────────────
r1 = _run({**BASE, "actions": _split(2, 1)})
check("A1 拆股后总成本基数不变（800000 不变, qty 1000→2000）",
      (r1.positions_end == {"X": 2000}) and (r1.cost_basis_end == {"X": 800_000})
      and r1.cash_row.end_cents == 1_000_000 and r1.cash_row.rounding_diff_cents == 0)

# ── A2 1:3 非整股 ⇒ E004 ────────────────────────────────────────────────────
try:
    _run({**BASE, "actions": _split(1, 3)})
    check("A2 非整股拆股 fail-closed E004", False)
except s.ExecutionInputError as e:
    check("A2 非整股拆股 fail-closed E004", e.code == s.ErrorCode.E004_UNIT)

# ── A3 未持仓股票公司行动 no-op ─────────────────────────────────────────────
try:
    r3 = _run({**BASE, "actions": _div("Z", 50) + _split(2, 1, "Z")})
    check("A3 未持仓股票分红/拆股为零数量 no-op（含审计记录）",
          r3.cash_row.end_cents == 1_000_000 and r3.cash_row.corp_actions_cents == 0
          and r3.positions_end == {"X": 1000} and r3.cost_basis_end == {"X": 800_000}
          and len([a for a in r3.corp_actions_applied if a["instrument"] == "Z"]) == 2)
except Exception as e:  # noqa: BLE001
    check("A3 未持仓股票分红/拆股为零数量 no-op（含审计记录）", False)
    print("   A3 异常:", type(e).__name__, str(e)[:140])

# ── A4 同日分红 + 拆股 ──────────────────────────────────────────────────────
r4 = _run({**BASE, "actions": _div() + _split(2, 1)})
check("A4 同日分红+拆股（现金+50000、qty×2、总基数不变）",
      r4.cash_row.corp_actions_cents == 50_000 and r4.cash_row.end_cents == 1_050_000
      and r4.positions_end == {"X": 2000} and r4.cost_basis_end == {"X": 800_000})

# ── A5 带拆股的账本重算 ─────────────────────────────────────────────────────
try:
    acc = recompute_account([r4], initial_cash_cents=1_000_000,
                            initial_positions={"X": 1000},
                            val_prices={DAY.isoformat(): {"X": 500}})
    check("A5 带拆股的账本重算恒等（现金 1,050,000 + 2000×500）",
          acc["equity_series"][-1]["equity_cents"] == 1_050_000 + 2000 * 500)
except Exception as e:  # noqa: BLE001
    check("A5 带拆股的账本重算恒等（现金 1,050,000 + 2000×500）", False)
    print("   A5 异常:", type(e).__name__, str(e)[:150])

# ── A6 单执行日可算（含执行前初始行）────────────────────────────────────────
try:
    st6 = perf_stats([{"date": SD.isoformat(), "equity_cents": 11_000_000},
                      {"date": DAY.isoformat(), "equity_cents": 11_100_000}])
    check("A6 单执行日可算（n_days=1, 首日收益可见）",
          st6["n_days"] == 1 and abs(st6["total_return"] - (11_100_000 / 11_000_000 - 1)) < 1e-12)
except Exception as e:  # noqa: BLE001
    check("A6 单执行日可算（n_days=1, 首日收益可见）", False)
    print("   A6 异常:", type(e).__name__, str(e)[:150])

# ── A7 首日大额成本体现在首日收益 ───────────────────────────────────────────
try:
    kw7 = {**BASE, "signals": [_sig(SD, "X", 1.0)],
           "bars_exec": {"X": _bar(DAY, "X", 10.0, 10.1, 9.9, 10.0, 1_000_000)},
           "states_exec": {"X": _state(DAY, "X")}, "liquidity": {"X": _liq(SD, "X")}}
    r7 = _run(kw7)
    acc7 = recompute_account([r7], initial_cash_cents=1_000_000, initial_positions={"X": 1000},
                             val_prices={DAY.isoformat(): {"X": 1000}},
                             initial_val_prices={"X": 1000}, initial_asof=SD)
    es = acc7["equity_series"]
    exp0 = 1_000_000 + 1000 * 1000
    exp1 = r7.cash_row.end_cents + sum(r7.positions_end.values()) * 1000
    check("A7 权益序列首行为执行前初始权益（费用体现在首日）",
          len(es) == 2 and es[0]["equity_cents"] == exp0 and es[1]["equity_cents"] == exp1
          and es[1]["equity_cents"] != exp0)
except Exception as e:  # noqa: BLE001
    check("A7 权益序列首行为执行前初始权益（费用体现在首日）", False)
    print("   A7 异常:", type(e).__name__, str(e)[:150])

# ── A8 跨日订单 + 公司行动 ──────────────────────────────────────────────────
try:
    kw8a = {**BASE, "signals": [_sig(SD, "X", 1.0)],
            "bars_exec": {"X": _bar(DAY, "X", 10.0, 10.1, 9.9, 10.0, 1_000_000)},
            "states_exec": {"X": _state(DAY, "X")}, "liquidity": {"X": _liq(SD, "X")}}
    r8a = _run(kw8a)
    DAY2 = date(2023, 8, 8)
    kw8b = {**BASE, "signal_date": DAY, "exec_date": DAY2, "signals": (),
            "prior": _rec(s.PortfolioState, asof_date=DAY,
                          cash_cents=r8a.cash_row.end_cents,
                          positions=dict(r8a.positions_end),
                          cost_basis_cents=dict(r8a.cost_basis_end)),
            "bars_signal": {"X": _bar(DAY, "X", 10.0, 10.1, 9.9, 10.0, 1000)},
            "bars_exec": {"X": _bar(DAY2, "X", 10.0, 10.1, 9.9, 10.0, 1_000_000)},
            "states_exec": {"X": _state(DAY2, "X")},
            "actions": [_rec(s.CorporateAction, ex_date=DAY2, instrument="X",
                             kind="SPLIT", split_num=2, split_den=1)]}
    r8b = _run(kw8b)
    acc8 = recompute_account([r8a, r8b], initial_cash_cents=1_000_000,
                             initial_positions={"X": 1000},
                             val_prices={DAY.isoformat(): {"X": 1000},
                                         DAY2.isoformat(): {"X": 500}},
                             initial_val_prices={"X": 1000}, initial_asof=SD)
    check("A8 跨日订单 + 拆股（基数不变、股数×2、序列 3 行）",
          r8b.cost_basis_end == {"X": r8a.cost_basis_end["X"]}
          and r8b.positions_end["X"] == 2 * r8a.positions_end["X"]
          and len(acc8["equity_series"]) == 3)
except Exception as e:  # noqa: BLE001
    check("A8 跨日订单 + 拆股（基数不变、股数×2、序列 3 行）", False)
    print("   A8 异常:", type(e).__name__, str(e)[:150])

# ── A9 停牌双源冲突 ⇒ E028 ──────────────────────────────────────────────────
try:
    _run({**BASE, "signals": [_sig(SD, "X", 1.0)],
          "bars_exec": {"X": _bar(DAY, "X", 10.0, 10.1, 9.9, 10.0, 1_000_000, suspended=True)},
          "states_exec": {"X": _state(DAY, "X", suspended=False)},
          "liquidity": {"X": _liq(SD, "X")}})
    check("A9 停牌双源冲突 fail-closed E028", False)
except s.ExecutionInputError as e:
    check("A9 停牌双源冲突 fail-closed E028", e.code == s.ErrorCode.E028_SUSPENSION_CONFLICT)
except Exception as e:  # noqa: BLE001
    check("A9 停牌双源冲突 fail-closed E028", False)
    print("   A9 异常:", type(e).__name__, str(e)[:150])

# ── A10 瀑布佣金分解与 half-up 一致 ─────────────────────────────────────────
try:
    kw10 = {**BASE, "signals": [_sig(SD, "X", 1.0)],
            "bars_exec": {"X": _bar(DAY, "X", 10.0, 10.1, 9.9, 10.0, 1_000_000)},
            "states_exec": {"X": _state(DAY, "X")}, "liquidity": {"X": _liq(SD, "X")}}
    r10 = _run(kw10)
    wf = waterfall([r10], commission_rate_bps=2.5)
    lay = wf["layers_cents"]
    tot_comm = sum(f.commission_cents for f in r10.fees)
    check("A10 佣金分解 rate+topup == 实际佣金（half-up 口径）",
          lay["commission_rate"] + lay["commission_minimum_topup"] == tot_comm
          and wf["rates_injected"] is True)
except Exception as e:  # noqa: BLE001
    check("A10 佣金分解 rate+topup == 实际佣金（half-up 口径）", False)
    print("   A10 异常:", type(e).__name__, str(e)[:150])

# ── A11 outer_real 须给初始估值点（fail-closed）─────────────────────────────
try:
    from certalpha.execution_metrics import build_metrics_report
    kw11 = {**BASE, "signals": [_sig(SD, "X", 1.0)],
            "bars_exec": {"X": _bar(DAY, "X", 10.0, 10.1, 9.9, 10.0, 1_000_000)},
            "states_exec": {"X": _state(DAY, "X")}, "liquidity": {"X": _liq(SD, "X")}}
    r11 = _run(kw11)
    common = dict(days=[r11], policy=P_FEE,
                  bindings={"protocol": {"path": "p", "protocol_id": "v1.2", "sha256": "x"}},
                  val_prices={DAY.isoformat(): {"X": 1000}},
                  initial_cash_cents=1_000_000, initial_positions={"X": 1000})
    try:
        build_metrics_report(**common, result_kind="outer_real")
        ok_a = False
    except s.ExecutionInputError as e:
        ok_a = e.code == s.ErrorCode.E002_MISSING_FIELD
    rep = build_metrics_report(**common, result_kind="outer_real",
                               initial_val_prices={"X": 1000}, initial_asof=SD)
    ok_b = (isinstance(rep, dict) and rep.get("result_kind") == "outer_real"
            and rep.get("schema") == "execution-metrics-report-v1")
    check("A11 outer_real 缺初始估值点 E002；给出后装配成功", bool(ok_a and ok_b))
except Exception as e:  # noqa: BLE001
    check("A11 outer_real 缺初始估值点 E002；给出后装配成功", False)
    print("   A11 异常:", type(e).__name__, str(e)[:150])

n_ok = sum(1 for _, ok in results if ok)
print("\n== 汇总:", n_ok, "/", len(results), "==")
print(json.dumps({"passed": n_ok, "total": len(results),
                  "status": "pass" if n_ok == len(results) else "fail",
                  "static_only": False, "skipped": 0}))
sys.exit(0 if n_ok == len(results) else 1)
