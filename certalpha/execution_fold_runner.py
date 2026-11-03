# -*- coding: utf-8 -*-
"""S4 多日多折 runner (纯合成; 全部规则委托 run_day, 本层只做编排).

设计决策
  * 分层: 折/日循环、状态链、结转过滤、折间隔离、场景网格编排在本层;
    资格/手数/参与率/现金封顶/公司行动/恒等式 (E011/E013/E014/E018)
    全部由 execution_core.run_day 断言 — 本层零复制规则。
  * 确定性: synthetic_fold_world 纯算术 (零随机/零外部数据), 同参同输出。
  * 场景网格: 默认读协议冻结 capital_grid_cny × participation_grid
    (4×4=16 格); R16/R17 — 全格并列披露, 不按数值择优。

接口
  run_fold(fold_world, policy, calendar=None) -> FoldResult
  run_scenario_grid(worlds, capitals_cny=None, participations=None) -> GridResult
  synthetic_fold_world(n_folds, n_days, n_stocks, ...) -> tuple[FoldWorld,...]
  publish_fold_evidence(root, name, grid, worlds) -> "published"|"unchanged"

数学
  折末权益 = cash_end + Σ 持仓×最新 signal 日收盘 (逐日 equity_signal 由 core 算);
  现金恒等逐日: end = begin + sell − buy − comm − stamp + corp (E018, rounding=0);
  参与率日额度 = volume×rate, 当日 usage 累计, 跨日重置 (core 口径);
  horizon: attempts 建单=1, 结转+1, ≥order_horizon_days 未尽 → HORIZON_EXPIRED。

坑 (运行时实证约束)
  a) 结转单仅 outstanding>0 且 status∈{OUTSTANDING,PARTIAL} 可传回 run_day,
     FILLED/CANCELLED 传入 → E004;
  b) actions.ex_date 必须 == 当日 exec_date, 否则 E005 — 非当日行动禁传入;
  c) liquidity.asof_date == signal_date (E005);
  d) 折间重置: 每折用 _fresh(base_initial) 新建 PortfolioState (深拷贝 dict)
     — 复用/变异共享 dict 会造成跨折状态污染;
  e) horizon 到期单已在 core 内转 CANCELLED, runner 不得再次结转;
  f) 公司行动只可挂在"确定被持有"的票上, 否则 core require_key → E016
     (合成世界: 行动日=轮动前, 首日必有成交的 top 票)。

预注册验收: tests/test_execution_fold_runner_gates.py FR-1..FR-10。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date as _Date
from datetime import timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

from certalpha import execution_schema as s
from certalpha.execution_core import DayResult, run_day
from certalpha.execution_evidence import publish_evidence, sha256_hex
from certalpha.execution_rates import default_stamp_calendar

REPO = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO / "docs" / "execution_protocol_v1.2.json"
_CODE_FILES = ("execution_schema.py", "execution_rates.py",
               "execution_core.py", "execution_evidence.py",
               "execution_metrics.py")

__all__ = ["DayInputs", "FoldWorld", "FoldResult", "GridCell", "GridResult",
           "synthetic_fold_world", "run_fold", "run_scenario_grid",
           "publish_fold_evidence"]


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class DayInputs:
    """一日输入切片 (signal 日 t → exec 日 e)。"""
    signal_date: _Date
    exec_date: _Date
    signals: tuple
    bars_signal: Mapping[str, s.MarketBar]
    bars_exec: Mapping[str, s.MarketBar]
    states_exec: Mapping[str, s.InstrumentState]
    liquidity: Mapping[str, s.LiquiditySnapshot]
    actions: tuple


@dataclass(frozen=True, slots=True)
class FoldWorld:
    """一折: 初始状态 + 有序日切片。base_initial 只读 — run_fold 每折 fresh。"""
    fold_id: str
    base_initial: s.PortfolioState
    days: tuple[DayInputs, ...]


@dataclass(frozen=True, slots=True)
class FoldResult:
    fold_id: str
    policy_id: str
    day_results: tuple[DayResult, ...]
    positions_end: Mapping[str, int]
    cost_basis_end: Mapping[str, int]
    cash_end_cents: int
    equity_series: tuple          # (signal_date_iso, cents|None) 每日
    residual_positions: Mapping[str, int]
    open_orders: tuple            # 折末仍可结转的单 (只报告, 不跨折传递)
    totals: Mapping[str, int]

    def to_record(self) -> dict[str, Any]:
        days = []
        for r in self.day_results:
            days.append({
                "signal_date": r.signal_date.isoformat(),
                "exec_date": r.exec_date.isoformat(),
                "cash_end_cents": r.cash_row.end_cents,
                "rounding_diff_cents": r.cash_row.rounding_diff_cents,
                "positions_end": dict(sorted(r.positions_end.items())),
                "n_orders": len(r.orders), "n_fills": len(r.fills),
                "n_fees": len(r.fees),
                "equity_signal_cents": r.equity_signal_cents,
            })
        return {
            "fold_id": self.fold_id, "policy_id": self.policy_id,
            "n_days": len(self.day_results), "days": days,
            "cash_end_cents": self.cash_end_cents,
            "residual_positions": dict(sorted(self.residual_positions.items())),
            "open_orders": len(self.open_orders),
            "totals": dict(sorted(self.totals.items())),
        }


@dataclass(frozen=True, slots=True)
class GridCell:
    capital_cny: int
    participation: float
    policy_id: str
    folds: tuple

    def to_record(self) -> dict[str, Any]:
        return {"capital_cny": self.capital_cny,
                "participation": self.participation,
                "policy_id": self.policy_id,
                "folds": [f.to_record() for f in self.folds]}


@dataclass(frozen=True, slots=True)
class GridResult:
    cells: tuple
    capitals_cny: tuple
    participations: tuple
    integrity: Mapping[str, Any]

    def to_record(self) -> dict[str, Any]:
        return {"capitals_cny": list(self.capitals_cny),
                "participations": list(self.participations),
                "n_cells": len(self.cells),
                "integrity": dict(sorted(self.integrity.items())),
                "cells": [c.to_record() for c in self.cells]}


# --------------------------------------------------------------------------- #
# 合成多日世界 (纯算术, 零随机)
# --------------------------------------------------------------------------- #
def _trading_days(start: _Date, n: int) -> list[_Date]:
    """n+1 个工作日 (跳周末), 用作 n 个 (signal, exec) 连续对。"""
    out: list[_Date] = []
    d = start
    while len(out) < n + 1:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def _mk_bar(d: _Date, inst: str, o: float, c: float, vol: int) -> s.MarketBar:
    return s.MarketBar.from_record({
        "date": d, "instrument": inst, "open": o, "high": max(o, c) + 0.05,
        "low": min(o, c) - 0.05, "close": c, "volume": vol,
        "amount": round(max(o, c) * vol, 2)})


def synthetic_fold_world(n_folds: int = 3, n_days: int = 6, n_stocks: int = 6,
                         *, base_date: _Date = _Date(2024, 1, 2),
                         volume: int = 100_000,
                         capital_cents: int = 10_000_000,
                         action_share_cents: int = 5,
                         top_percentile: float = 0.50) -> tuple[FoldWorld, ...]:
    """确定性多折世界。

每折: top_percentile 决定首段 top-k 票 (score 恒定); 行动日 (j=n_days//2
的 exec 日) 挂 top 票现金分红 (此段 top 自首日必有成交 → 必被持有);
行动日之后 top 轮动到下一组 (触发清仓卖, 打卖先买后/部分成交)。
    """
    del top_percentile  # 目标集由 build_targets 按 policy 算; 世界只给信号
    worlds: list[FoldWorld] = []
    for k in range(n_folds):
        start = base_date + timedelta(days=7 * k)
        tds = _trading_days(start, n_days)
        j_act = max(1, n_days // 2)
        days: list[DayInputs] = []
        for j in range(n_days):
            t, e = tds[j], tds[j + 1]
            insts = [f"S{i:02d}" for i in range(n_stocks)]
            close_t = {i: round(10.0 + 0.5 * n + 0.03 * j, 2)
                       for n, i in enumerate(insts)}
            open_e = {i: round(close_t[i] + 0.02, 2) for i in insts}
            close_e = {i: round(open_e[i] + 0.03, 2) for i in insts}
            # 首段 top = 轮动 k; 行动日之后轮动 k+1 (旧 top 出池 → 清仓卖)
            rot = k % n_stocks if j < j_act else (k + 1) % n_stocks
            top_prev = insts[k % n_stocks]   # 轮动前 top: 首日必有成交 → 行动日必持有
            sig = []
            for n, i in enumerate(insts):
                rank = (n - rot) % n_stocks           # 轮动: 越靠前分越高
                score = (n_stocks - rank) / 10.0
                sig.append(s.SignalRow(
                    date=t, instrument=i, score=score, model_id="synfold",
                    fold_id=f"f{k + 1}",
                    prediction_hash=f"syn-fold{k}-d{j}-{i}"))
            acts: tuple = ()
            if j == j_act:
                acts = (s.CorporateAction(
                    ex_date=e, instrument=top_prev, kind="CASH_DIVIDEND",
                    per_share_cents=action_share_cents),)
            days.append(DayInputs(
                signal_date=t, exec_date=e, signals=tuple(sig),
                bars_signal={i: _mk_bar(t, i, close_t[i], close_t[i], volume)
                             for i in insts},
                bars_exec={i: _mk_bar(e, i, open_e[i], close_e[i], volume)
                           for i in insts},
                states_exec={i: s.InstrumentState.from_record({
                    "date": e, "instrument": i, "listed": True, "st": False,
                    "suspended": False, "board": "MAIN", "lot_size": 100,
                    "currency": "CNY", "listing_date": _Date(2015, 1, 1)})
                    for i in insts},
                liquidity={i: s.LiquiditySnapshot(
                    instrument=i, asof_date=t, adv20_cny=1e9, sigma20=0.015,
                    history_days=250) for i in insts},
                actions=acts))
        worlds.append(FoldWorld(
            fold_id=f"f{k + 1}",
            base_initial=s.PortfolioState(
                asof_date=days[0].signal_date, cash_cents=capital_cents,
                positions={}, cost_basis_cents={}),
            days=tuple(days)))
    return tuple(worlds)


def _fresh(st: s.PortfolioState) -> s.PortfolioState:
    """折间隔离: 新对象 + dict 深一层拷贝 (共享 dict 变异 = 跨折污染)。"""
    return s.PortfolioState(asof_date=st.asof_date, cash_cents=st.cash_cents,
                            positions=dict(st.positions),
                            cost_basis_cents=dict(st.cost_basis_cents))


# --------------------------------------------------------------------------- #
# 折执行
# --------------------------------------------------------------------------- #
def run_fold(fw: FoldWorld, policy: s.ExecutionPolicy,
             calendar=None) -> FoldResult:
    """单折: fresh 初始态 → 日循环 (run_day) → 结转过滤 → 折末残余报告。

资金权威: 初始现金 = policy.capital_cents (场景网格每格由政策注入资本;
世界 base_initial 只供结构/持仓初值), 折间 fresh 隔离。
    """
    cal = default_stamp_calendar() if calendar is None else calendar
    prior = _fresh(s.PortfolioState(
        asof_date=fw.base_initial.asof_date,
        cash_cents=policy.capital_cents,
        positions=dict(fw.base_initial.positions),
        cost_basis_cents=dict(fw.base_initial.cost_basis_cents)))
    open_orders: tuple = ()
    results: list[DayResult] = []
    equity: list[tuple[str, int | None]] = []
    n_comm = n_stamp = n_notional = n_fills = 0
    n_part_cap = n_horizon = 0
    for d in fw.days:
        # 行动按持仓过滤 (E2 生产语义): 世界侧挂 fold 级全量行动 (装配期持仓是
        # 运行期知识, 各格持仓不同), 非持仓票行动经济恒等于 0 股 (cash+=0×rate,
        # split 0→0); 不过滤会触发 core require_key (run_day L315) — 直接调用
        # run_day 的方仍按原 fail-closed 契约不变。过滤确定性由 (持仓, 行动) 皆
        # 确定性导出, 不引入择优/泄漏面。
        acts = tuple(a for a in d.actions if a.instrument in prior.positions)
        res = run_day(
            signal_date=d.signal_date, exec_date=d.exec_date,
            signals=d.signals, prior=prior, bars_signal=d.bars_signal,
            bars_exec=d.bars_exec, states_exec=d.states_exec,
            liquidity=d.liquidity, prior_orders=open_orders,
            actions=acts, policy=policy, calendar=cal)
        results.append(res)
        equity.append((res.signal_date.isoformat(), res.equity_signal_cents))
        prior = _fresh(s.PortfolioState(
            asof_date=res.exec_date, cash_cents=res.cash_row.end_cents,
            positions=dict(res.positions_end),
            cost_basis_cents=dict(res.cost_basis_end)))
        # 结转过滤 (坑 a/e): 仅未完成单可结转; CANCELLED 已在 core 内终结
        open_orders = tuple(
            o for o in res.orders
            if o.status in (s.OrderStatus.OUTSTANDING, s.OrderStatus.PARTIAL)
            and o.outstanding_qty > 0)
        for f in res.fills:
            n_fills += 1
            n_notional += f.fill_qty * f.fill_price_cents
            if f.unfilled_reason is s.LedgerReason.PARTICIPATION_CAPPED:
                n_part_cap += 1
        for fee in res.fees:
            n_comm += fee.commission_cents
            n_stamp += fee.stamp_tax_cents
        n_horizon += sum(1 for o in res.orders
                         if o.reason is s.LedgerReason.HORIZON_EXPIRED)
    last = results[-1]
    return FoldResult(
        fold_id=fw.fold_id, policy_id=policy.policy_id,
        day_results=tuple(results),
        positions_end=dict(last.positions_end),
        cost_basis_end=dict(last.cost_basis_end),
        cash_end_cents=last.cash_row.end_cents, equity_series=tuple(equity),
        residual_positions=dict(last.positions_end), open_orders=open_orders,
        totals={"days": len(results), "fills": n_fills,
                "notional_cents": n_notional, "commission_cents": n_comm,
                "stamp_tax_cents": n_stamp, "fee_cents": n_comm + n_stamp,
                "participation_capped_fills": n_part_cap,
                "horizon_expired": n_horizon})


# --------------------------------------------------------------------------- #
# 场景网格
# --------------------------------------------------------------------------- #
def protocol_grids() -> tuple[tuple[int, ...], tuple[float, ...]]:
    """协议冻结 capital_grid_cny × participation_grid (现场读, 不另抄值)。"""
    p = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    caps = tuple(int(x) for x in p["capital_grid_cny"]["value"])
    parts = tuple(float(x) for x in p["participation_grid"]["value"])
    return caps, parts


def run_scenario_grid(worlds: Sequence[FoldWorld], *,
                      capitals_cny: Sequence[int] | None = None,
                      participations: Sequence[float] | None = None,
                      calendar=None) -> GridResult:
    """全格并列执行: 每格 fresh policy + 共享只读世界 + 每折 fresh 状态。

R16/R17: 输出全格, 不择优; 完整性 = 格数 = |caps|×|parts| 且每格折数相同。
    """
    caps_def, parts_def = protocol_grids()
    caps = tuple(capitals_cny) if capitals_cny is not None else caps_def
    parts = tuple(participations) if participations is not None else parts_def
    before = [json.dumps({"cash": w.base_initial.cash_cents,
                          "pos": dict(w.base_initial.positions),
                          "basis": dict(w.base_initial.cost_basis_cents)},
                         sort_keys=True) for w in worlds]
    cells: list[GridCell] = []
    for cap in caps:
        for part in parts:
            policy = s.ExecutionPolicy.from_record({
                **s.DEFAULT_POLICY_VALUES,
                "policy_id": f"grid_c{cap}_p{part}",
                "capital_cents": int(round(cap * 100)),
                "participation_rate": float(part)})
            folds = tuple(run_fold(w, policy, calendar) for w in worlds)
            cells.append(GridCell(capital_cny=cap, participation=part,
                                  policy_id=policy.policy_id,
                                  folds=folds))
    after = [json.dumps({"cash": w.base_initial.cash_cents,
                         "pos": dict(w.base_initial.positions),
                         "basis": dict(w.base_initial.cost_basis_cents)},
                        sort_keys=True) for w in worlds]
    n_expected = len(caps) * len(parts)
    integrity = {
        "cells_expected": n_expected,
        "cells_run": len(cells),
        "grids_from_protocol": (caps == caps_def and parts == parts_def),
        "worlds_readonly_unchanged": before == after,
        "every_cell_folds_complete": all(
            len(c.folds) == len(tuple(worlds)) for c in cells),
        "unique_policy_ids": len({c.policy_id for c in cells}) == len(cells),
    }
    integrity["all_pass"] = all(
        v for k, v in integrity.items() if isinstance(v, bool))
    return GridResult(cells=tuple(cells), capitals_cny=caps,
                      participations=parts, integrity=integrity)


# --------------------------------------------------------------------------- #
# 合成证据发布
# --------------------------------------------------------------------------- #
def _code_sha() -> str:
    blob = b"".join((REPO / "certalpha" / n).read_bytes() for n in _CODE_FILES)
    return hashlib.sha256(blob).hexdigest()


def _world_bytes(worlds: Sequence[FoldWorld]) -> bytes:
    rec = {"folds": []}
    for w in worlds:
        days = []
        for d in w.days:
            days.append({
                "signal_date": d.signal_date.isoformat(),
                "exec_date": d.exec_date.isoformat(),
                "signals": [{"date": r.date.isoformat(),
                             "instrument": r.instrument, "score": r.score,
                             "model_id": r.model_id, "fold_id": r.fold_id,
                             "prediction_hash": r.prediction_hash}
                            for r in d.signals],
                "bars_signal": {i: b.to_record() if hasattr(b, "to_record")
                                else {"close_c": b.close_c}
                                for i, b in sorted(d.bars_signal.items())},
                "bars_exec": {i: b.to_record() if hasattr(b, "to_record")
                              else {"close_c": b.close_c}
                              for i, b in sorted(d.bars_exec.items())},
                "actions": [{"ex_date": a.ex_date.isoformat(),
                             "instrument": a.instrument, "kind": a.kind,
                             "per_share_cents": a.per_share_cents,
                             "split_num": a.split_num,
                             "split_den": a.split_den}
                            for a in d.actions],
            })
        rec["folds"].append({"fold_id": w.fold_id,
                             "initial_cash_cents": w.base_initial.cash_cents,
                             "days": days})
    return json.dumps(rec, sort_keys=True, ensure_ascii=True,
                      separators=(",", ":")).encode()


def _report_html(grid: GridResult) -> bytes:
    rows = []
    for c in grid.cells:
        fees = sum(f.totals["fee_cents"] for f in c.folds)
        fills = sum(f.totals["fills"] for f in c.folds)
        exp = sum(f.totals["horizon_expired"] for f in c.folds)
        resid = sum(sum(f.residual_positions.values()) for f in c.folds)
        rows.append(
            f"<tr><td>{c.capital_cny}</td><td>{c.participation}</td>"
            f"<td>{c.policy_id}</td><td>{fees}</td><td>{fills}</td>"
            f"<td>{exp}</td><td>{resid}</td></tr>")
    html = ("<!doctype html><meta charset='utf-8'>"
            "<title>execution fold synthetic grid</title>"
            "<table border=1><tr><th>capital_cny</th><th>participation</th>"
            "<th>policy_id</th><th>fee_cents</th><th>fills</th>"
            "<th>horizon_expired</th><th>residual_shares</th></tr>"
            + "".join(rows) + "</table>"
            "<p>PROVISIONAL SYNTHETIC — 纯合成网格全格并列, 无真实 outer 数据, "
            "不按数值择优 (R16/R17)。</p>")
    return html.encode("utf-8")


def publish_fold_evidence(root: Path | str, name: str, grid: GridResult,
                          worlds: Sequence[FoldWorld]) -> str:
    """发布合成折证据包: policy.json + world.json + grid.json + report.html。

绑定: code (core 五件现场) / policy / inputs (world) / fold_runner / grid。
    """
    pol_bytes = json.dumps(
        [{"capital_cny": c.capital_cny, "participation": c.participation,
          "policy_id": c.policy_id} for c in grid.cells],
        sort_keys=True, ensure_ascii=True, indent=1).encode()
    world_bytes = _world_bytes(worlds)
    grid_bytes = json.dumps(grid.to_record(), sort_keys=True,
                            ensure_ascii=True, indent=1).encode()
    report = _report_html(grid)
    files = {"policy.json": pol_bytes, "world.json": world_bytes,
             "grid.json": grid_bytes, "report.html": report}
    bindings = {"code": _code_sha(), "policy": sha256_hex(pol_bytes),
                "inputs": sha256_hex(world_bytes),
                "fold_runner": sha256_hex(
                    Path(__file__).read_bytes()),
                "grid": sha256_hex(grid_bytes)}
    return publish_evidence(Path(root), name, files, bindings)
