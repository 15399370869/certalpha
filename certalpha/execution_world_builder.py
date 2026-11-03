"""E2.2/E2.3 生产世界组装: READY manifest → FoldWorld (供 run_fold / run_scenario_grid)。

组装规则 (E2.2/E2.3 逐项落点, 每条对应报告 checks 键):
    calendar_t1             signal t 必须 ∈ trading_calendar 且存在下一交易日 e>t
                            (任一缺失 → E024; 日历尽头缺 T+1 即拒, 不静默最后日执行)。
    universe_membership     每条信号票必须 ∈ 当日 universe_snapshot (E025);
                            当日宇宙行缺失 → E027 (as-of 缺行, 不回退邻日)。
    asof_state_prefix       instrument_state 取 effective_date ≤ e 的最大行;
                            无行 (仅未来行) → E027 — 未来状态永不回填。
    liquidity_exact_day     liquidity 取 (t, instrument) 精确日行; 缺 → E027
                            (core L463 另验 asof_date==signal_date, 双闸同向)。
    fold_windows_disjoint   manifest.fold_windows 声明则三验: 键集=实际折集、
                            每条预测落本折窗内、窗互斥 (否则 E026);
                            未声明 → 从预测推导 [min,max], 推导窗仍须互斥
                            (交织折/同日跨折 → E026)。
    signals_unique          全预测 (signal_date, instrument) 唯一 (E001, 含跨模型/跨折)。
    signal_bar_presence     每信号票的 t 日 raw bar 必须存在 (E002 — 组装期 fail-closed,
                            与 core 运行时 E005 估值硬错同向); bars_exec 不预检 —
                            执行日缺行是协议 SUSPENDED 结转路径, 非数据错误。

    公司行动: 按 exec 日挂载 (仅 fold 内票) — **fold 级全量挂载, 运行期按持仓
    过滤**: 持仓是运行期知识 (各情景格持仓不同), 装配期不可知; run_fold 已落
    `a.instrument in prior.positions` 过滤 (非持仓票行动经济恒等于 0 股,
    cash+=0×rate / split 0→0; core require_key L315 直调契约不变)。
    cash>0 → CASH_DIVIDEND (round-half-up 到分, s.round_half_up_to_cent);
    split (num,den)≠(1,1) → SPLIT; 两者皆无 → no-op (计入报告, 不产对象)。
    同行现金+拆分同时存在 → 产两个对象 (core L314 按序消费, 非 dict 覆盖)。
    board 推导自代码前缀 (60/00→MAIN, 30→GEM, 688/689→STAR, 4/8/9→BSE;
    无法推导 → E008); v1.1 输入无 board 列, 推导规则入报告可审计。
    lot_size=100 (沪深A股申报单位市场常数; 决策用 policy.lot_size — InstrumentState
    .lot_size 不进 core 决策), currency="CNY" (模板 market 字段)。
    base_initial: 空仓零持仓, cash=initial_cash_cents — 结构初值;
    资金权威在 policy.capital_cents (run_fold 每折 fresh, 协议 §4)。
    from_record 一律传 ISO 字符串 (schema._date 契约), DayInputs/索引用 date 对象。

零真实数据访问: 一切路径经 manifest + 根包含闸 (production_io)。
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from datetime import date as _Date
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

from certalpha import execution_fold_runner as fr
from certalpha import execution_production_io as pio
from certalpha import execution_schema as s

__all__ = ["build_production_worlds", "ProductionWorlds", "derive_board"]


def _day(v: Any, source: str) -> _Date:
    try:
        return _Date.fromisoformat(str(v))
    except ValueError:
        raise s.ExecutionInputError(
            s.ErrorCode.E005_DATE_ORDER, f"{source} 日期非法: {v!r}") from None


def derive_board(instrument: str) -> s.Board:
    """board 推导规则 (代码前缀, 见模块头); 无法推导 → E008 fail-closed。"""
    code = str(instrument).split(".", 1)[0]
    if code[:3] in ("688", "689"):
        return s.Board.STAR
    if code[:1] == "3":
        return s.Board.GEM
    if code[:2] in ("60", "00"):
        return s.Board.MAIN
    if code[:1] in ("4", "8", "9"):
        return s.Board.BSE
    raise s.ExecutionInputError(
        s.ErrorCode.E008_UNKNOWN_STATE,
        f"无法从代码前缀推导 board: {instrument!r}")


@dataclass(frozen=True, slots=True)
class ProductionWorlds:
    """组装产物: 只读世界 + 结构报告 (报告非冻结件, 只增不改)。"""
    worlds: tuple[fr.FoldWorld, ...]
    report: Mapping[str, Any]


def _norm_declared(
    raw: Any, folds: Mapping[str, Any],
) -> dict[str, tuple[_Date, _Date]]:
    """manifest.fold_windows 规范化 + 键集/结构校验 (E026)。"""
    if not isinstance(raw, Mapping):
        raise s.ExecutionInputError(
            s.ErrorCode.E026_FOLD_WINDOW,
            f"fold_windows 须为对象, 得 {type(raw).__name__}")
    out: dict[str, tuple[_Date, _Date]] = {}
    for k, v in raw.items():
        fk = str(k)
        if not (isinstance(v, (list, tuple)) and len(v) == 2):
            raise s.ExecutionInputError(
                s.ErrorCode.E026_FOLD_WINDOW,
                f"fold_windows[{fk}] 须 [start, end], 得 {v!r}")
        sd = _day(v[0], f"fold_windows[{fk}][0]")
        ed = _day(v[1], f"fold_windows[{fk}][1]")
        if sd > ed:
            raise s.ExecutionInputError(
                s.ErrorCode.E026_FOLD_WINDOW,
                f"fold_windows[{fk}] start {sd} > end {ed}")
        out[fk] = (sd, ed)
    if set(out) != set(folds):
        raise s.ExecutionInputError(
            s.ErrorCode.E026_FOLD_WINDOW,
            f"fold_windows 键集 {sorted(out)} != 实际折集 {sorted(folds)}")
    return out


def _check_disjoint(
    windows: Mapping[str, tuple[_Date, _Date]], source: str,
) -> None:
    ordered = sorted(windows.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0]))
    for (fa, (sa, ea)), (fb, (sb, _eb)) in zip(ordered, ordered[1:]):
        if sb <= ea:
            raise s.ExecutionInputError(
                s.ErrorCode.E026_FOLD_WINDOW,
                f"{source}: 折窗重叠 {fa}=[{sa},{ea}] 与 {fb}=[{sb},…] "
                f"(OOF 日不可跨折)")


def _fold_sort_key(
    fid: str, windows: Mapping[str, tuple[_Date, _Date]],
) -> tuple[_Date, int, str]:
    return (windows[fid][0], int(fid) if fid.isdigit() else 1 << 62, fid)


def build_production_worlds(
    manifest: Mapping[str, Any], *,
    allowed_roots: Sequence[Path],
    cutoff: _Date,
    initial_cash_cents: int = 0,
) -> ProductionWorlds:
    """READY manifest → (FoldWorld,…)+报告; 任何一闸不过即 ExecutionInputError。"""
    inp = pio.load_production_inputs(
        manifest, allowed_roots=allowed_roots, cutoff=cutoff)

    cal = inp.calendar
    if not cal:
        raise s.ExecutionInputError(
            s.ErrorCode.E002_MISSING_FIELD, "trading_calendar 为空")
    cal_set = set(cal)

    # ---- 索引: bars / state / liquidity / universe / actions -------------------
    bars_t: dict[_Date, dict[str, s.MarketBar]] = {}
    for b in inp.bars_raw:
        bars_t.setdefault(b.date, {})[b.instrument] = b
    state_rows: dict[str, list[tuple[_Date, dict]]] = {}
    for r in inp.instrument_state:
        state_rows.setdefault(r["instrument"], []).append(
            (_day(r["effective_date"], "instrument_state.effective_date"), r))
    for rows in state_rows.values():
        rows.sort(key=lambda kv: kv[0])
    state_dates: dict[str, list[_Date]] = {
        k: [d for d, _ in rows] for k, rows in state_rows.items()}
    liq_by: dict[tuple[_Date, str], dict] = {}
    for r in inp.liquidity:
        liq_by[(_day(r["signal_date"], "liquidity.signal_date"),
                r["instrument"])] = r
    uni_by: dict[_Date, set[str]] = {}
    for r in inp.universe:
        uni_by.setdefault(_day(r["signal_date"], "universe.signal_date"),
                          set()).add(r["instrument"])
    act_by: dict[_Date, list[dict]] = {}
    for r in inp.corporate_actions:
        act_by.setdefault(_day(r["ex_date"], "corporate_actions.ex_date"),
                          []).append(r)

    # ---- 预测分折: 跨折/跨模型信号唯一 + 折窗 --------------------------------
    if not inp.predictions:
        raise s.ExecutionInputError(
            s.ErrorCode.E002_MISSING_FIELD, "oof_prediction 为空 — 无法成折")
    seen_sig: set = set()
    folds: dict[str, list[tuple[_Date, dict]]] = {}
    for r in inp.predictions:
        t = _day(r["signal_date"], "oof_prediction.signal_date")
        inst = r["instrument"]
        if (t, inst) in seen_sig:
            raise s.ExecutionInputError(
                s.ErrorCode.E001_DUP_KEY,
                f"oof_prediction 重复信号键 ({t}, {inst}) — 跨折/跨模型重复")
        seen_sig.add((t, inst))
        folds.setdefault(str(r["fold_id"]), []).append((t, r))

    derived: dict[str, tuple[_Date, _Date]] = {}
    for fid, rows in folds.items():
        ts = [t for t, _ in rows]
        derived[fid] = (min(ts), max(ts))
    declared_raw = manifest.get("fold_windows")
    if declared_raw is not None:
        declared = _norm_declared(declared_raw, folds)
        for fid, rows in folds.items():
            lo, hi = declared[fid]
            for t, _r in rows:
                if not (lo <= t <= hi):
                    raise s.ExecutionInputError(
                        s.ErrorCode.E026_FOLD_WINDOW,
                        f"预测日 {t} 落在折 {fid} 声明窗外 [{lo},{hi}]")
        _check_disjoint(declared, "fold_windows(声明)")
        windows, mode = declared, "declared"
    else:
        windows, mode = derived, "derived"
    _check_disjoint(derived, "fold_windows(推导)")

    order = sorted(folds, key=lambda fid: _fold_sort_key(fid, windows))

    # ---- 逐折逐日组装 ----------------------------------------------------------
    worlds: list[fr.FoldWorld] = []
    fold_reports: list[dict[str, Any]] = []
    totals_signals = 0
    actions_emitted = 0
    actions_noop = 0
    all_insts: set[str] = set()

    for fid in order:
        rows = folds[fid]
        by_day: dict[_Date, list[dict]] = {}
        for t, r in rows:
            by_day.setdefault(t, []).append(r)
        dates = sorted(by_day)
        fold_set = sorted({r["instrument"] for _t, r in rows})
        all_insts.update(fold_set)
        days: list[fr.DayInputs] = []

        for t in dates:
            # E024: T+1 映射 (在日历内 + 存在下一交易日)
            if t not in cal_set:
                raise s.ExecutionInputError(
                    s.ErrorCode.E024_CALENDAR_GAP,
                    f"signal_date {t} 不在 trading_calendar (fold {fid})")
            idx = bisect.bisect_right(cal, t)
            if idx >= len(cal):
                raise s.ExecutionInputError(
                    s.ErrorCode.E024_CALENDAR_GAP,
                    f"trading_calendar 无 {t} 的 T+1 下一交易日 (fold {fid})")
            e = cal[idx]

            # E027/E025: 当日宇宙
            uni = uni_by.get(t)
            if not uni:
                raise s.ExecutionInputError(
                    s.ErrorCode.E027_MISSING_ASOF,
                    f"universe_snapshot 缺 {t} 当日行 (fold {fid})")

            # 信号 + 估值 bar 预检 (E025/E002) + SignalRow
            present_t = bars_t.get(t, {})
            signals: list[s.SignalRow] = []
            for r in by_day[t]:
                inst = r["instrument"]
                if inst not in uni:
                    raise s.ExecutionInputError(
                        s.ErrorCode.E025_UNIVERSE_VIOLATION,
                        f"{t} 信号票 {inst} 不在当日 universe (fold {fid})")
                if inst not in present_t:
                    raise s.ExecutionInputError(
                        s.ErrorCode.E002_MISSING_FIELD,
                        f"bars_raw 缺 {t} 信号票 {inst} 的 raw bar (fold {fid})")
                signals.append(s.SignalRow.from_record({
                    "date": t.isoformat(),
                    "instrument": inst,
                    "score": r["score"],
                    "model_id": str(r["model_id"]),
                    "fold_id": fid,
                    "prediction_hash": str(r["prediction_sha256"]),
                }))
            signals.sort(key=lambda x: (-x.score, x.instrument))
            totals_signals += len(signals)

            bars_signal = {i: present_t[i] for i in fold_set if i in present_t}
            present_e = bars_t.get(e, {})
            bars_exec = {i: present_e[i] for i in fold_set if i in present_e}

            # E027: as-of 状态 (≤e 最大行; 仅未来行即拒)
            states: dict[str, s.InstrumentState] = {}
            for inst in fold_set:
                rows_i = state_rows.get(inst)
                if not rows_i:
                    raise s.ExecutionInputError(
                        s.ErrorCode.E027_MISSING_ASOF,
                        f"instrument_state 缺 {inst} 任何行 (fold {fid})")
                j = bisect.bisect_right(state_dates[inst], e)
                if j == 0:
                    raise s.ExecutionInputError(
                        s.ErrorCode.E027_MISSING_ASOF,
                        f"instrument_state[{inst}] 只有 {state_dates[inst][0]}"
                        f" 之后的行 (> exec {e}) — 未来状态禁回填 (fold {fid})")
                r = rows_i[j - 1][1]
                ld = _day(r["listing_date"], "instrument_state.listing_date")
                dd_raw = r.get("delisting_date")
                dd = None if dd_raw in (None, "") else _day(
                    dd_raw, "instrument_state.delisting_date")
                listed = (e >= ld) and (dd is None or e <= dd)
                states[inst] = s.InstrumentState.from_record({
                    "date": e.isoformat(),
                    "instrument": inst,
                    "listed": bool(listed),
                    "st": bool(r["st_flag"]),
                    "suspended": bool(r["is_suspended"]),
                    "board": derive_board(inst).value,
                    "lot_size": 100,
                    "currency": "CNY",
                    "listing_date": ld.isoformat(),
                })

            # E027: 当日流动性 (信号票精确日)
            liq: dict[str, s.LiquiditySnapshot] = {}
            for r in by_day[t]:
                inst = r["instrument"]
                lr = liq_by.get((t, inst))
                if lr is None:
                    raise s.ExecutionInputError(
                        s.ErrorCode.E027_MISSING_ASOF,
                        f"liquidity 缺 ({t}, {inst}) 精确日行 (fold {fid})")
                liq[inst] = s.LiquiditySnapshot(
                    instrument=inst, asof_date=t,
                    adv20_cny=lr["adv20_cny"], sigma20=lr["sigma20"],
                    history_days=lr["history_days"])

            # 公司行动 (exec 日挂载, 仅 fold 内票; no-op 计数)
            acts: list[s.CorporateAction] = []
            for r in act_by.get(e, []):
                inst = r["instrument"]
                if inst not in fold_set:
                    continue
                cash = float(r["cash_dividend_per_share_adjustment"])
                num = int(r["split_numerator"])
                den = int(r["split_denominator"])
                if cash < 0:
                    raise s.ExecutionInputError(
                        s.ErrorCode.E004_UNIT,
                        f"corporate_actions[{t},{inst}] 现金分红为负: {cash}")
                if num < 1 or den < 1:
                    raise s.ExecutionInputError(
                        s.ErrorCode.E004_UNIT,
                        f"corporate_actions[{t},{inst}] 拆分比非正: {num}/{den}")
                cents = (s.round_half_up_to_cent(
                    Decimal(str(cash)) * 100) if cash > 0 else 0)
                if cents > 0:
                    acts.append(s.CorporateAction.from_record({
                        "ex_date": e.isoformat(), "instrument": inst,
                        "kind": "CASH_DIVIDEND", "per_share_cents": int(cents)}))
                if (num, den) != (1, 1):
                    acts.append(s.CorporateAction.from_record({
                        "ex_date": e.isoformat(), "instrument": inst,
                        "kind": "SPLIT", "split_num": num, "split_den": den}))
                if cents == 0 and (num, den) == (1, 1):
                    actions_noop += 1
            acts.sort(key=lambda a: (a.ex_date, a.instrument, a.kind))
            actions_emitted += len(acts)

            days.append(fr.DayInputs(
                signal_date=t, exec_date=e, signals=tuple(signals),
                bars_signal=bars_signal, bars_exec=bars_exec,
                states_exec=states, liquidity=liq, actions=tuple(acts)))

        base = s.PortfolioState.from_record({
            "asof_date": dates[0].isoformat(),
            "cash_cents": int(initial_cash_cents),
            "positions": {}, "cost_basis_cents": {}})
        worlds.append(fr.FoldWorld(
            fold_id=fid, base_initial=base, days=tuple(days)))
        fold_reports.append({
            "fold_id": fid,
            "days": len(days),
            "first_signal": dates[0].isoformat(),
            "last_signal": dates[-1].isoformat(),
            "exec_end": days[-1].exec_date.isoformat(),
            "instruments": len(fold_set),
        })

    report: dict[str, Any] = {
        "schema": "execution-production-world-report-v1",
        "fold_windows": mode,
        "folds": fold_reports,
        "totals": {
            "folds": len(worlds),
            "days": sum(f["days"] for f in fold_reports),
            "signals": totals_signals,
            "instruments": len(all_insts),
            "actions_emitted": actions_emitted,
            "actions_noop": actions_noop,
        },
        "checks": ["calendar_t1", "universe_membership", "asof_state_prefix",
                   "liquidity_exact_day", "fold_windows_disjoint",
                   "signals_unique", "signal_bar_presence"],
        "board_derivation": "code_prefix: 60/00=MAIN, 30=GEM, 688/689=STAR, "
                            "4/8/9=BSE (无法推导→E008)",
        "lot_size_source": "100=沪深A股申报单位市场常数 (决策用 policy.lot_size)",
        "cutoff": cutoff.isoformat(),
        "protocol_sha256": str(
            (manifest.get("protocol") or {}).get("sha256", "")),
    }
    return ProductionWorlds(worlds=tuple(worlds), report=report)
