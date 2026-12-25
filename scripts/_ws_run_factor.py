"""工作台因子运行器 — 被 workspace_server.py 以子进程调用, 单次运行一个因子.

两种模式:
    --mode prescreen  廉价预筛: 编译 + 前视检测 + RankIC/ICIR/覆盖度/换手 (秒级)
    --mode confirm    严格确认: confirmation_cn_equity profile 全链
                      (中性化/可交易/成本/流动性/universe + DSR/PBO/holdout)

--demo 时用合成面板(离线内置演示回退, 无需 data/exp_data); 否则读真实快照。
输出约定: 最后一行打印 "##WS_RESULT## {json}" 供服务器解析; 人类可读日志走
stdout 其余行(进审计字段), 错误走 stderr。退出码 0=运行完成(判定见 JSON),
2=参数错误, 1=执行异常。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 乱码根因(2026-10-06 实锤): 本脚本被 workspace_server 以子进程调用, 父进程按
# utf-8 解码 stdout; 但中文 CSMARows 上未设 PYTHONUTF8/PYTHONIOENCODING 时, 子进程
# 的 sys.stdout 默认按本地码页(cp936)写出 → 中文变 GBK 字节 → 父进程解出 mojibake
# (现象: report_snapshot 的 note 显示成 "Top-10 ��ͷ���, ���߳ɱ0.155%/...")。
# 无论父进程怎么启动本进程, 这里强制本进程全部输出走 UTF-8。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass  # 某些流不支持 reconfigure, 保持原状(父进程侧仍有兜底解码)

from certalpha.backtest_data_guard import (BacktestDataGapError, require_complete_backtest_inputs,
    require_execution_evidence, write_data_gap_failure)

from certalpha.trial_ledger import LedgerError
from certalpha.factor_window import (SIGNAL_VERSION, SCORE_VERSION, score_metadata,
                                     selection_sign, signal_window, with_membership)

from certalpha.reference_policy import WS_PROTOCOL_VERSION

# 预筛阈值契约(与 certalpha.prescreen.PrescreenThresholds 默认一致):
#   |RankIC|>=0.02 且 ICIR>=0.3 且覆盖>=80% (formulaic-alpha-mining 第4步)
# 此前真实数据误用 (0.01, 0.05, 0.80), 阈值松 20/6 倍 → 弱因子被误判"通过基础验证"。
PRESCREEN_THRESHOLDS = None   # 运行时取 PrescreenThresholds() 默认, 避免两处硬编码


def _ast_hash(expression: str) -> str:
    """表达式语义归一化后的 AST 指纹(与 orchestrator.canonical_ast_hash 同源)。"""
    from certalpha.orchestrator import canonical_ast_hash
    return canonical_ast_hash(expression)


BLACKLIST_FILE = None  # 惰性初始化


def _blacklist_path() -> Path:
    """黑名单文件: <RUNS_DIR>/blacklist.json (与 trial ledger 同级)"""
    global BLACKLIST_FILE
    if BLACKLIST_FILE is None:
        from certalpha._paths import RUNS_DIR
        BLACKLIST_FILE = Path(RUNS_DIR) / "blacklist.json"
    return BLACKLIST_FILE


def _load_blacklist() -> list[str]:
    """读黑名单 ast_hash 列表。损坏/缺失返回空列表。"""
    p = _blacklist_path()
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return [str(x) for x in (data.get("hashes") or [])]
    except (json.JSONDecodeError, OSError, AttributeError):
        return []


def _is_blacklisted(expression: str) -> bool:
    """该表达式(语义归一化后)是否在黑名单(用户主动标记不再复测)。"""
    try:
        return _ast_hash(expression) in set(_load_blacklist())
    except Exception:
        return False


def _dominant_window(expression: str) -> int | None:
    """从表达式提取主窗口字面量(启发式: 最大整数常量, 通常为 lookback 窗口)。

    供参数族扰动绑定: 单因子没有可识别窗口时, build_param_family_returns 无法
    AST 绑定 → PBO 恒空(范畴正确)。取最大整数常量让简单因子也能构建参数族。
    """
    import ast as _ast
    try:
        tree = _ast.parse(expression, mode="eval")
    except SyntaxError:
        return None
    ints = [n.value for n in _ast.walk(tree)
            if isinstance(n, _ast.Constant) and isinstance(n.value, int)
            and not isinstance(n.value, bool)]
    if not ints:
        return None
    # 排除 0/1(通常为位移/平滑系数而非窗口)
    windows = [v for v in ints if v >= 2]
    return max(windows) if windows else max(ints)


def _pchip_limitation(report: dict) -> str:
    fields = "、".join(report.get("fields") or [])
    examples = report.get("examples") or []
    sample = "；".join(
        f"{e.get('code')} {e.get('date')} {e.get('field')}={e.get('value')}"
        for e in examples[:3])
    text = (
        f"行情短缺口用 PCHIP 保形插值填补：{report.get('filled_cells', 0):,} 个股票日，"
        f"涉及 {report.get('stocks', 0)} 只股票，字段 {fields or '无'}；"
        f"仅填补两侧均有观测的连续 1–{report.get('max_gap', 3)} 个交易日，"
        f"实际最长 {report.get('longest_gap', 0)} 日。填补值是合成观测，已逐格标注，"
        "原始数据不改写；回测可以使用，但 IC、收益、换手和分层结果可能受插值影响。"
        "填补格保留原 is_tradable 状态，不会把合成价格变成可成交价。"
    )
    if report.get("suspended_cells"):
        text += (f"其中 {report['suspended_cells']:,} 个填补格落在停牌日，"
                 "这些日期仍为不可交易；若因子或标签用到该价格，属于合成观测；"
                 "停牌日的 volume/amount 也为插值，不代表真实成交。")
    if sample:
        text += f"示例：{sample}。"
    if report.get("cells_truncated"):
        text += "逐格明细超过 20,000 行，CSV 仅保留前 20,000 行。"
    if report.get("unfilled_cells"):
        text += (f"另有 {report['unfilled_cells']:,} 个缺失格未填补（端点、超过 "
                 f"{report.get('max_gap', 3)} 日或缺口一侧无观测），进入有效样本时仍由数据守卫中断。")
    return text


def _attach_pchip_report(result: dict, paper_check, data_info, workdir) -> None:
    report = (data_info or {}).get("pchip_fill") if isinstance(data_info, dict) else None
    if not report or not report.get("filled_cells"):
        return
    result["pchip_fill"] = {k: v for k, v in report.items() if k != "cells"}
    if isinstance(paper_check, dict):
        paper_check.setdefault("limitations", []).append(_pchip_limitation(report))
    cells = report.get("cells") or []
    if cells:
        import pandas as pd
        pd.DataFrame(cells).to_csv(
            Path(workdir, "pchip_fill_cells.csv"), index=False, encoding="utf-8-sig")
    Path(workdir, "pchip_fill_report.json").write_text(
        json.dumps(result["pchip_fill"], ensure_ascii=False, indent=2), encoding="utf-8")


def _dynamic_holdout(panel, start_date: str, end_date: str) -> str:
    """封存终审切点: 固定协议默认 2023-09-01 (2026-09-08 时间轴切割).

    旧设计对任何自定义区间取"区间 80% 处"动态切点 —— 每次换区间必得
    新切点, 等于每次自选区间都能"看一次新尾巴", 与一次性封存终审的
    协议承诺矛盾(第三轮审计 G1 连带发现)。现改为:
      · 切点恒等于 DEFAULT_HOLDOUT_START(2023-09-01), 不随区间漂移
      · 面板起点晚于切点(如自定义区间整段在 2023-09 后) → 无封存段可审,
        拒绝而非降级为动态切点(降级=绕过封存纪律)
    """
    from certalpha.holdout import DEFAULT_HOLDOUT_START
    cut = DEFAULT_HOLDOUT_START
    try:
        if len(panel) >= 10 and str(panel.index[0])[:10] >= cut:
            raise ValueError(
                f"面板起点 {str(panel.index[0])[:10]} 晚于封存切点 {cut}: "
                "所选区间整段落在封存段内 —— 拒绝(动态切点=绕过一次性封存纪律, "
                "G1 审计修复)。挖掘段请截断至 2023-08-31 之前。")
    except ValueError:
        raise
    except Exception:  # noqa: BLE001 — 索引异常交给主链报错
        pass
    return cut


def _pending_file(workdir: str) -> Path:
    """待确认队列: 运行目录 certalpha_runs/workspace/<run_id>/ 的父目录即共享 workspace。"""
    return Path(workdir).parent / "pending_confirm.jsonl"


def _check_duplicate(expression: str, trial_kind: str) -> dict | None:
    """运行前按 ast_hash 查重(同阶段): 命中返回摘要, 未命中 None。

    预筛/确认是不同阶段 —— 预筛后跑确认是正常流程, 不可跨阶段误判重复,
    故按 trial_kind(exploration=预筛 / confirmatory=确认)隔离。
    注意: icir_observed 是 trial 的补充观测(不带 trial_kind), 与 process_entry
    分开统计 —— 用 process_entry 判"是否有过同阶段试验", 用 icir_observed 取最近 ICIR。
    """
    from certalpha import trial_ledger as tl
    all_prior = tl.prior_trials_for(_ast_hash(expression))
    entries = [e for e in all_prior
               if e.get("trial_kind") == trial_kind
               and e.get("event_type") == "process_entry"]
    if not entries:
        return None
    keys = {e["trial_key"] for e in entries}
    icirs = [e.get("icir") for e in all_prior
             if e.get("event_type") == "icir_observed" and e.get("trial_key") in keys
             and e.get("icir") is not None]
    return {
        "ast_hash": _ast_hash(expression),
        "n_prior_trials": len(entries),
        "last_icir": icirs[0] if icirs else None,
    }


def _record_prescreen_trial(spec, protocol_hash: str, ast_hash: str) -> int:
    from certalpha import trial_ledger as tl
    return tl.increment(
        label=spec.factor_id, event_type="process_entry", factor_id=spec.factor_id,
        family_id=spec.params.get("family", ""), seed=42, protocol_hash=protocol_hash,
        campaign_id="ws_play", ast_hash=ast_hash, trial_kind="exploration",
        selection_reason="workspace_prescreen")


def _record_prescreen_observation(spec, icir: float, protocol_hash: str,
                                  ast_hash: str, trial_id: int) -> None:
    from certalpha import trial_ledger as tl
    tl.append_observation(spec.factor_id, icir, trial_id=trial_id,
                          family_id=spec.params.get("family", ""), seed=42,
                          protocol_hash=protocol_hash, campaign_id="ws_play", ast_hash=ast_hash)


def _append_pending(workdir: str, entry: dict) -> None:
    """预筛通过 → 追加待确认队列(按 ast_hash 去重)。

    §6.5 并发安全: 本追加(子进程)与服务端 _confirm_pending 整表重写
    (父进程)跨进程并发, 读-去重-写整段持文件锁, 防丢更新。
    """
    from certalpha.task_control import atomic_write_text, file_lock
    p = _pending_file(workdir)
    try:
        with file_lock(p, timeout=10.0) as acquired:
            if not acquired:
                raise LedgerError("待确认队列锁超时，已停止写入")
            text = p.read_text(encoding="utf-8") if p.exists() else ""
            existing = [json.loads(line) for line in text.splitlines() if line.strip()]
            if not entry.get("ast_hash") or any(not isinstance(row, dict) or not row.get("ast_hash") for row in existing):
                raise LedgerError("待确认队列缺少有效公式指纹，已停止写入")
            if any(row["ast_hash"] == entry["ast_hash"] for row in existing):
                return
            if text and not text.endswith("\n"):
                text += "\n"
            atomic_write_text(p, text + json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
    except (OSError, ValueError, TypeError) as exc:
        raise LedgerError(f"待确认队列读写失败：{exc}") from exc


# ---------------------------------------------------------------------------
# 实时进度: 运行器分块计算, 每块原子写 workdir/live.json, 服务器轮询透出
# ---------------------------------------------------------------------------

def _live_write(workdir: str, payload: dict):
    try:
        p = Path(workdir) / "live.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = str(p) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, p)
    except Exception:  # noqa: BLE001 — 实时进度失败不阻塞主计算
        pass


def _live(workdir: str, stage: str, pct: int, **extra):
    _live_write(workdir, {"stage": stage, "pct": pct, "ts": _now_ts(), **extra})


def _now_ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# 历史描述性图表序列: Top-N 多头组合(不是成交账本)
#   T 日信号 → T+1 开盘成交 → 持有 hold 日 → 扣换手成本
#   nav(策略) / bench(全市场等权基准) / drawdown / ic20 / turnover
# 先核对所有已选股票的标签；缺失时整段收益不发布，不允许中途发布不完整净值。
# ---------------------------------------------------------------------------

def _prescreen_window(panel, fwd, factor, mask, *, metadata=None):
    """Slice the already evaluated signal, retaining its original lookback history."""
    if not factor.index.equals(panel.index) or not factor.columns.equals(fwd.columns):
        raise BacktestDataGapError("factor", "因子输出与标签日期/股票轴不一致")
    factor, details = signal_window(factor, panel, mask)
    if metadata is not None:
        metadata["signal_window"] = details
    start = factor.index[0]
    return (panel.loc[start:], fwd.loc[start:], factor,
            mask.loc[factor.index, factor.columns].astype(bool) if mask is not None else None)


def _exploration_chart(workdir, calendar_ic, layers, hold, check, metrics):
    """Report observed cross sections only. Returns come from the execution ledger."""
    import numpy as np

    ic = {str(day)[:10]: float(v) if np.isfinite(v) else None for day, v in calendar_ic.items()}
    rows = [{**row, "rankic": ic[row["date"]]} for row in layers]
    Path(workdir, "exploration_layers.json").write_text(
        json.dumps({"horizon": hold, "order": "ascending_selection_score",
                    "spread": "Q1-Q5", "days": rows}, allow_nan=False), encoding="utf-8")
    mature_dates = {str(day)[:10] for day in calendar_ic.index[:-hold]}
    mature = [row for row in rows if row["date"] in mature_dates]
    days = sum(all(x is not None for x in row["returns"]) for row in mature)
    total = sum(sum(row["members"]) for row in mature)
    observed = sum(sum(row["observed"]) for row in mature)
    metrics.update(layer_days=days, layer_member_observations=total,
                   layer_observed_returns=observed, layer_spread_order="Q1-Q5")
    if not days:
        check["limitations"].append("没有五组都具备收益观测的交易日，分层结果不可用。")
    if total != observed:
        check["limitations"].append(
            f"每日按信号先分五组，再统计可观察收益。到期的 {total:,} 个股票日中有 {total-observed:,} 个"
            "缺少收益，不补零、不换股。缺失若集中在特定组，组间比较可能有偏。")
    if len(calendar_ic) > hold:
        check["limitations"].append(f"最后 {hold} 个交易日的前瞻标签尚不完整，不计入 IC 或分层均值。")
    # Match the history renderer while keeping this diagnostic free of synthetic NAV.
    points = [{"d": str(day)[:10], "v": round(float(value), 6)}
              for day, value in calendar_ic.dropna().rolling(20, min_periods=1).mean().items()]
    return ({"nav": [], "bench": [], "drawdown": [], "turnover": [], "ic20": points},
            {"evidence_scope": "exploratory_signal", "hold": hold, "layer_days": days,
             "claim_boundary": "五组均值为可观察的远期收益。组合业绩另取完整成交账本。"})


def _chart_series(factor_fn, panel, fwd, workdir: str,
                  top_n: int = 10, hold: int = 5, cost: float = 0.00155,
                  chunk: int = 40, universe_mask=None, expression: str = "", calendar_ic=None) -> tuple[dict, dict]:
    import numpy as np
    import pandas as pd
    from certalpha.legacy_diagnostics import asof_target, target_record, diagnostic_metadata
    for name, value in (("top_n", top_n), ("hold", hold), ("chunk", chunk)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(cost, bool) or not np.isfinite(cost) or cost < 0:
        raise ValueError("cost must be finite and nonnegative")
    factor = factor_fn(panel)
    if not isinstance(factor, pd.DataFrame) or not isinstance(fwd, pd.DataFrame):
        raise ValueError("chart factor and labels must be DataFrames")
    if (not isinstance(factor.index, pd.DatetimeIndex) or factor.index.hasnans
            or factor.index.has_duplicates or not factor.index.is_monotonic_increasing
            or factor.columns.has_duplicates):
        raise ValueError("chart dates and securities must be unique; dates must be increasing")
    if not factor.index.equals(panel.index):
        raise ValueError("chart factor dates must match panel")
    if np.isinf(factor.to_numpy(dtype=float)).any():
        raise ValueError("chart factor contains infinite values")
    if not factor.index.equals(fwd.index) or not factor.columns.equals(fwd.columns):
        raise ValueError("chart labels must match factor dates and securities")
    if universe_mask is not None:
        factor = factor.where(universe_mask.reindex(
            index=factor.index, columns=factor.columns, fill_value=False).fillna(False).astype(bool))
    require_complete_backtest_inputs(panel, fwd, hold=hold, expression=expression,
                                     universe_mask=universe_mask, factor=factor)
    dates = factor.index
    nav, bench_nav, prev_pick = 1.0, 1.0, set()
    rets: list[float] = []
    pts_nav, pts_bench, pts_dd, pts_to = [], [], [], []
    peak = 1.0
    targets = []
    periods = list(dates[::hold])
    for k, t in enumerate(periods):
        i = dates.get_loc(t)
        if i + hold >= len(dates):
            break
        f = factor.iloc[i]
        r = fwd.iloc[i]
        selected = asof_target(f, top_n, minimum_extra=5)
        if not selected:
            if targets:  # Initial factor warmup is allowed; a later hole is not a cash return.
                raise BacktestDataGapError("factor", "持有期间有效信号中断", date=t)
            continue
        pick = set(selected)
        target = target_record(t, selected, r)
        targets.append(target)
        to = 1 - len(pick & prev_pick) / top_n if prev_pick else 1.0
        prev_pick = pick
        if target["unavailable_return_codes"]:
            raise BacktestDataGapError("selected_returns", "已选股票收益缺失", date=t,
                                       codes=target["unavailable_return_codes"])
        ret = float(r.loc[selected].mean(skipna=False))
        ret_net = ret - cost * to
        if (r.loc[selected] < -1).any() or not np.isfinite(ret_net) or ret_net <= -1:
            raise ValueError(f"invalid diagnostic net return at {t}: {ret_net}")
        nav *= 1 + ret_net
        if not np.isfinite(nav):
            raise ValueError(f"nonfinite diagnostic NAV at {t}")
        # Benchmark membership is also fixed before looking at its labels.
        eligible = f.index[np.isfinite(f)]
        benchmark = r.reindex(eligible)
        if np.isfinite(benchmark).all():
            bench_ret = float(benchmark.mean(skipna=False))
            if (benchmark < -1).any():
                raise ValueError(f"invalid benchmark return at {t}: {bench_ret}")
            bench_nav *= 1 + bench_ret
            if not np.isfinite(bench_nav):
                raise ValueError(f"nonfinite benchmark NAV at {t}")
        else:
            missing_codes = benchmark.index[~np.isfinite(benchmark)]
            raise BacktestDataGapError("benchmark", "基准收益缺失", date=t, codes=missing_codes)
        peak = max(peak, nav)
        d = str(dates[i + hold])[:10]
        pts_nav.append({"d": d, "v": round(nav, 4)})
        pts_bench.append({"d": d, "v": round(bench_nav, 4) if np.isfinite(bench_nav) else None})
        pts_dd.append({"d": d, "v": round(nav / peak - 1, 4)})
        pts_to.append({"d": d, "v": round(to, 3)})
        rets.append(ret_net)
        prev_pick = pick
        if k % chunk == 0 and k > 0:
            pct = 20 + int(60 * k / max(len(periods), 1))
            _live(workdir, "历史描述性诊断计算（非成交净值）", min(pct, 80))
    # 每日 RankIC → 20 日滚动均值(压缩到周频点, 控制体积)
    ic_pts: list[dict] = []
    ics: list[float] = []
    if calendar_ic is None:
        from certalpha.prescreen import daily_rank_ic
        calendar_ic = daily_rank_ic(factor, fwd).reindex(dates)
    for j, d in enumerate(dates[:-hold]):
        ic = calendar_ic.at[d]
        if np.isfinite(ic):
            ics.append(float(ic))
        if (j+1) % 5 == 0 or j == len(dates)-hold-1:
            window = ics[-20:]
            if window:
                ic_pts.append({"d": str(d)[:10],
                               "v": round(sum(window) / len(window), 4)})
        if j % 600 == 0:
            _live(workdir, "IC 序列计算(增量)", min(82 + j * 10 // max(len(dates), 1) * 8 // 10, 92))
    meta = diagnostic_metadata(targets)
    if not rets:
        raise BacktestDataGapError("factor", "没有足够可评价的持有期")
    summary = _chart_summary(rets, pts_nav, dates)
    summary.update(top_n=top_n, hold=hold, cost=cost, benchmark_status="DESCRIPTIVE_ONLY")
    return (
        {"nav": pts_nav, "bench": pts_bench, "drawdown": pts_dd,
         "ic20": ic_pts, "turnover": pts_to, "evidence_scope": meta["evidence_scope"],
         "claim_boundary": meta["claim_boundary"]},
        {**meta, **summary},
    )


def _chart_summary(rets: list[float], pts_nav: list[dict], dates) -> dict:
    import math
    if len(rets) < 5:
        return {"n_periods": len(rets), "note": "样本不足, 图表仅供参考"}
    nav_last = pts_nav[-1]["v"] if pts_nav else 1.0
    span_days = max((dates[-1] - dates[0]).days / 365.25, 1e-9)
    ann = nav_last ** (1 / span_days) - 1
    mean = sum(rets) / len(rets)
    var = sum((x - mean) ** 2 for x in rets) / max(len(rets) - 1, 1)
    sd = math.sqrt(var)
    # 年化因子按实际观测频率(期数/年), 不得用日频 244 硬编码
    ppy = max(len(rets) / span_days, 1e-9)
    sharpe = mean / sd * math.sqrt(ppy) if sd > 0 else 0.0
    peak, mdd = 1.0, 0.0
    for p in pts_nav:
        peak = max(peak, p["v"])
        mdd = min(mdd, p["v"] / peak - 1)
    wins = sum(1 for x in rets if x > 0)
    return {"n_periods": len(rets), "ann_ret": round(ann, 4),
            "sharpe": round(sharpe, 3), "max_dd": round(mdd, 4),
            "win_rate": round(wins / len(rets), 3),
            "periods_per_year": round(ppy, 1),
            "note": "历史描述性 Top-10 诊断, 单边成本0.155%/换手; 非成交账本，不支持可交易收益结论"}


def _execution_metrics(port: dict) -> dict:
    """One formal-return projection for prescreen and confirm, with no chart fallback."""
    import math

    summary = port.get("summary") or {}
    net = (port.get("portfolio") or {}).get("net") or {}
    available = port.get("status") == "COMPUTED" and bool(net)
    formal = {}
    for public, field in (("ann_ret", "cagr"), ("sharpe", "sharpe"),
                          ("max_dd", "max_drawdown")):
        value = net.get(field) if available else None
        # A malformed/nonfinite ledger metric is unavailable, never a chart fallback.
        formal[public] = (float(value) if isinstance(value, (int, float))
                          and not isinstance(value, bool) and math.isfinite(value) else None)
    formal["return_metrics_source"] = (
        "portfolio_execution" if available and any(v is not None for v in formal.values())
        else "UNAVAILABLE")
    formal["portfolio_execution_status"] = port.get("status")
    formal["portfolio_execution_reason"] = port.get("reason")
    formal["portfolio_analytics"] = port.get("analytics") if available else None
    for field in ("gross_return", "net_return", "turnover", "commission", "stamp_tax",
                  "spread_cost", "slippage_cost", "impact_cost", "unfilled_weight", "cash_weight",
                  "blocked_buy_count", "blocked_sell_count", "capacity_estimate",
                  "delisting_writeoff_count", "delisting_writeoff"):
        formal[f"portfolio_{field}"] = summary.get(field) if available else None
    return formal


def _check_universe_claim(name: str, expression: str, data_info: dict) -> str | None:
    """O3 命名校验: 因子名声称 A500/ZZ1000 但实际数据池不符 → 返回警告文本。

    背景(2026-09-05 实锤): E4/B2/R20 因子名带 _ZZ1000, 但工作台默认 static
    数据源是 HS300 快照池(285只, 600/601 占52%), 名字与数据不符导致与平台
    (真 ZZ1000 PIT 池)对比时 40pp 收益差无法归因。此校验让"名实不符"在
    运行当场暴露, 而不是事后对账时才发现。
    """
    claim = None
    n = str(name or "")
    n_upper = n.upper()
    if "A500" in n_upper or "中证A500" in n:
        claim = "a500"
    elif "ZZ1000" in n_upper or "中证1000" in n or "1000" in n:
        claim = "zz1000"
    elif "ZZ500" in n_upper or "中证500" in n:
        claim = "zz500"
    if claim is None:
        return None
    actual = str(data_info.get("universe") or "")
    stocks = int(data_info.get("stocks") or 0)
    style = str((data_info.get("pool_profile") or {}).get("style") or "")
    mismatch = (claim not in actual.lower()) or (
        claim == "zz1000" and stocks < 500) or (
        claim in ("a500", "zz500") and stocks < 300)
    if mismatch:
        return (f"[池校验警告] 因子名声称 {claim.upper()} 但实际数据池为 "
                f"'{actual or '未知'}'({stocks}只, {style or '风格未知'}) —— "
                f"IC/收益均非 {claim.upper()} 口径, 请改用 csmar 数据源+"
                f"--universe {claim} 重跑, 或修正因子命名")
    return None


def _fingerprints(cfg) -> dict:
    """Build current run identity from real bytes, never latest pointers.

    Historical fields remain with explicit ``legacy_*`` names.  A real-data
    run fails closed when its declared data root cannot be hashed.  Synthetic
    demo data has no source bytes and is marked as a generated-spec identity.
    """
    import hashlib
    from pathlib import Path

    from certalpha import manifests as mf
    from certalpha.orchestrator import protocol_hash
    from certalpha.run_fingerprint import (
        build_protocol_fingerprint,
        build_run_certificate,
        canonical_json_bytes,
        protocol_payload_from_config,
        summary,
    )

    execution = {
        "workspace_protocol_name": getattr(cfg, "_ws_protocol_name", ""),
        "workspace_protocol_version": WS_PROTOCOL_VERSION,
    }
    protocol = protocol_payload_from_config(cfg, extra=execution)
    data_root = getattr(cfg, "_ws_data_root", None)
    if data_root:
        repo_root = Path(__file__).resolve().parents[1]
        certificate = build_run_certificate(
            repo_root,
            data_root,
            protocol,
            follow_data_directory_links=bool(
                getattr(cfg, "_ws_follow_data_directory_links", False)),
        )
        out = summary(certificate)
        out.update({
            "protocol_name": execution["workspace_protocol_name"],
            "protocol_version": WS_PROTOCOL_VERSION,
            "data_scope": getattr(cfg, "_ws_data_scope", "full-recognized-tree"),
            "legacy_code_pointer": mf.code_manifest_hash(),
            "legacy_data_anchor": getattr(cfg, "_ws_data_hash", "") or "",
            "legacy_protocol_short": protocol_hash(cfg),
        })
        return out

    proto = build_protocol_fingerprint(protocol)
    generated = {
        "kind": "synthetic_generated_data",
        "generator": "scripts._ws_run_factor._demo_panel",
        "seed": 2026,
        "rows": 420,
        "assets": 40,
    }
    data_digest = hashlib.sha256(
        b"certalpha/generated-data/v1\x00" + canonical_json_bytes(generated)
    ).hexdigest()
    return {
        "schema": "certalpha-run-fingerprint-v1",
        "algorithm": "sha256",
        "code": "",
        "data": data_digest,
        "protocol": proto["root_sha256"],
        "run": "",
        "real_byte_verified": False,
        "reason": "synthetic demo has no external data bytes",
        "protocol_name": execution["workspace_protocol_name"],
        "protocol_version": WS_PROTOCOL_VERSION,
        "legacy_protocol_short": protocol_hash(cfg),
    }


def _demo_panel():
    """合成面板(AR(1) 潜在信号), 与 tests 口径一致 —— 离线演示回退。

    字段: close(对数价) + volume(与|收益|正相关的合成量, 支持 corr(volume,...)
    类量价表达式演示; 2026-09-10 评委环境审计: 旧版只挂 close, AI 生成的量价
    表达式在演示模式必崩 NameError: name 'volume' is not defined)。
    """
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(2026)
    n, k = 420, 40
    dates = pd.bdate_range("2016-01-04", periods=n)
    cols = [f"SZ{i:05d}" for i in range(k)]
    latent = rng.normal(0, 1, (n, k))
    for t in range(1, n):
        latent[t] += 0.85 * latent[t - 1]
    rets = pd.DataFrame(0.010 * latent / latent.std()
                        + rng.normal(0, 0.02, (n, k)), index=dates, columns=cols)
    price = 100 * np.exp(rets.cumsum())
    close_df = pd.DataFrame(np.log(price), index=dates, columns=cols)
    # 合成数据也必须遵守注册协议的 t+1 开盘成交语义，不能以“演示”为由
    # 偷换成 close-to-close。open 使用独立、确定性隔夜扰动生成。
    open_price = price * np.exp(rng.normal(0, 0.003, (n, k)))
    open_df = pd.DataFrame(np.log(open_price), index=dates, columns=cols)
    noise = np.abs(rng.normal(1.0, 0.15, (n, k)))
    volume_df = pd.DataFrame(1e6 * (1 + 2.0 * rets.abs()
                                    / (rets.rolling(20).std() + 1e-9)).clip(0.2, 8)
                             * noise, index=dates, columns=cols)
    panel = pd.concat([close_df, open_df, volume_df], axis=1,
                      keys=["close", "open", "volume"])
    fwd = price.shift(-5) / open_price.shift(-1) - 1
    return panel, fwd, {"stocks": k, "days": n, "start": str(dates[0].date()),
                        "end": str(dates[-1].date()), "source": "合成面板(离线演示)"}


def _resolve_universe_mask(bundle):
    """从 bundle 解析按日 universe_mask 及启用原因(挖掘/确认两路共用).

    启用条件(任一):
      * 面板直接提供逐日 universe_member（含区间内没有换样的情形）
      * PIT 成分快照 ≥2 期(逐期成分切换真实生效)
      * 退市存活 mask 已并入面板(G4: T≥退市日逐日剔除必须生效)
    """
    panel = getattr(bundle, "panel", None)
    if panel is not None and "universe_member" in panel:
        # Keep missing flags visible to the data guard. bool(NaN) is true.
        return panel["universe_member"], {"enabled": True,
            "reason": "PIT panel universe_member",
            "universe_type": getattr(bundle, "universe_type", "")}
    meta = getattr(bundle, "meta", None) or {}
    n_snap = int(meta.get("universe_pit_n_snapshots") or 0)
    um = getattr(bundle, "universe_mask", None)
    if n_snap >= 2 and um is not None:
        return um, {"enabled": True,
                    "reason": f"PIT快照{n_snap}期已启用按日universe",
                    "universe_type": getattr(bundle, "universe_type", "")}
    if meta.get("delisting_mask", {}).get("applied") and um is not None:
        return um, {"enabled": True,
                    "reason": "退市存活mask已接线(G4): 按日剔除T≥退市日",
                    "universe_type": getattr(bundle, "universe_type", "")}
    return None, {"enabled": False,
                  "reason": f"PIT快照仅{n_snap}期(<2), 交集为空保持关闭",
                  "universe_type": getattr(bundle, "universe_type", "")}


def _real_panel(data_source: str = "static", start_date: str = "",
                end_date: str = "", universe: str = "hs300", expression: str | None = None,
                *, history_only=False, paper_inspired=False, exclude=None,
                pchip_max_gap: int = 3):
    """加载真实数据面板。

    data_source:
      * "static"  (默认): 本地 HS300 后复权快照 data/exp_data (离线, 秒级)
      * "csmar": 学校平台导出的 CSMAR 日线 parquet 世界 data_csmar/ (用户裁定
        2026-09-13: 全面禁用 akshare; 行情+真PIT成分+财务as-of 单一事实源)
    """
    import pandas as pd
    if data_source == "csmar":
        from certalpha.csmar_loader import csmar_available
        if not csmar_available():
            raise FileNotFoundError(
                "data_csmar/ 未就位 —— 请从学校平台导出 CSMAR zip 并运行 "
                "scripts/ingest_csmar.py 摄取 (纯代码包不含行情, 演示请用 --demo)")
        # 正式工作台只经统一 PIT 数据层取市场数据。t 日收盘后形成信号，
        # 下游 build_fwd_returns(..., timing="next_open") 于 t+1 开盘执行，
        # 因而这里使用 after_close，而不是把 t 日行情错误再滞后一日。
        from certalpha.factor_contract import DATA_SOURCE_FIELDS
        from certalpha.pit_data import get_panel
        from certalpha.index_pit_v1 import PREFIX12, PIN12, FIRST, POOLS
        versioned = history_only and universe in POOLS
        if not versioned and universe not in ("hs300", "a500", "zz1000", "all"):
            raise ValueError("所选股票池须走十指数历史研究")
        _universe = universe
        query_pool = PREFIX12 + universe if versioned else universe
        if versioned:
            from certalpha.chat_index_scope import history_start
            start_date = max(FIRST, history_start(universe, start_date, end_date))
        # 因子计算字段之外同时挂载组合执行所需的 PIT 状态。组合层不得再从
        # open/close 猜停牌、退市、一字板或复权口径。
        _execution_fields = {
            "adjustment_factor", "universe_member", "is_listed", "is_delisted",
            "listing_date", "is_suspended", "is_tradable", "is_st", "has_market_row",
            "is_one_price_limit_up", "is_one_price_limit_down", "limit_status_known",
        }
        _available = set(DATA_SOURCE_FIELDS["csmar"])
        if expression is not None:
            import ast
            names = {n.id for n in ast.walk(ast.parse(expression, mode="eval")) if isinstance(n, ast.Name)}
            _available &= names | {"close","open","high","low","volume","amount"}
        _fields = sorted(_available | _execution_fields)
        # The existing PIT quarantine blanks the affected financial versions
        # from their first conflict onward. A missing value stays missing.
        extra = {}
        if paper_inspired and not versioned:
            from certalpha.csmar_loader import FIN_CSMAR_FIELDS
            from certalpha.factor_contract import CSMAR_DERIVED_FIELDS
            if _available.intersection(set(FIN_CSMAR_FIELDS) | CSMAR_DERIVED_FIELDS):
                extra["quarantine_invalid"] = True
        pit = get_panel(
            fields=_fields, universe=query_pool,
            start=start_date or "20150101", end=end_date or pd.Timestamp.today().date(),
            asof_rule="after_close", adjustment="csmar_total_return",
            availability_lag=0, exclude=exclude, **extra)
        bundle, panel = pit.bundle, pit.data
        pchip_report = None
        if int(pchip_max_gap or 0) > 0:
            from certalpha.gap_fill import fill_panel_gaps
            suspend = None
            if "is_suspended" in panel.columns.get_level_values(0):
                suspend = panel["is_suspended"].fillna(False).astype(bool)
            panel, pchip_report = fill_panel_gaps(
                panel, max_gap=int(pchip_max_gap), suspend_mask=suspend)
        if versioned:
            from types import SimpleNamespace
            coverage = pit.metadata["universe_coverage"]
            if (pit.metadata["source_manifest_anchor"] != PIN12 or not coverage["membership_complete"]
                    or coverage["index_code"] != POOLS[universe][0]):
                raise ValueError("十指数历史成分版本或覆盖范围不符")
            bundle = SimpleNamespace(meta={}, universe_type=pit.metadata["universe_type"])
        bundle.panel = panel
        bundle.close = panel["close"]
        # Use the same PIT roster for labels, corporate actions and execution.
        # The loader's full-window quality screen can omit historical constituents.
        bundle.codes = list(bundle.close.columns)
        bundle.open_ = panel["open"]
        bundle.high = panel["high"]
        bundle.low = panel["low"]
        bundle.volume = panel["volume"]
        bundle.amount = panel["amount"]
        from certalpha.pit_data import get_corporate_actions
        _actions = get_corporate_actions(
            codes=bundle.codes,
            start=str(panel.index.min().date()), end=str(panel.index.max().date()),
            exclude=exclude)
        bundle.corporate_actions = _actions["rows"]
        bundle.meta["corporate_actions"] = _actions["metadata"]
        info = {
            "stocks": len(bundle.codes), "days": len(panel.index),
            "start": str(panel.index.min().date()), "end": str(panel.index.max().date()),
            "source": pit.metadata["source"], "universe": _universe,
            "corporate_action_rows": len(_actions["rows"]),
            "corporate_action_source": _actions["metadata"]["source"],
            "corporate_action_data_anchor": _actions["metadata"]["data_anchor"],
            "exclusions": list(exclude or []),
            "pit_query_hash": pit.metadata["query_hash"],
            "pit_contract_hash": pit.metadata["query"]["base_contract"] if versioned else pit.metadata["contract_hash"],
            "asof_rule": "after_close", "adjustment": "csmar_total_return",
            "universe_type": pit.metadata["universe_type"],
        }
        if pchip_report:
            info["pchip_fill"] = pchip_report
        if extra.get("quarantine_invalid"):
            incidents = pit.metadata["finance"].get("blocked_financial_versions", [])
            info["financial_exclusions"] = incidents
        if versioned:
            info.update(pit_source="v1.2", snapshot_sha256=PIN12, index_code=coverage["index_code"],
                        historical_publication_verified=coverage["historical_publication_verified"])
        return bundle, panel, info
    from certalpha._paths import CACHE_DIR
    from certalpha.panel_loader import build_panel
    bundle = build_panel(CACHE_DIR)
    panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
    # P0 数据接入: 挂载估值面板(asof 铁律), 失败静默降级为无估值变量
    try:
        from certalpha.value_loader import attach_value_panels, attach_panels
        from certalpha._paths import DATA_DIR
        from certalpha.fund_loader import load_estimate_panels, load_finance_panels
        n_val = attach_value_panels(bundle, Path(DATA_DIR) / "fund_cache" / "value",
                                    fields=("pe_ttm", "pb", "ps", "pcf", "peg",
                                            "total_mv", "float_mv", "pe_static"))
        est = load_estimate_panels(Path(DATA_DIR) / "fund_cache" / "estimate",
                                   bundle.panel.index, bundle.codes,
                                   fields=("rpt_cnt_3m", "rating_num"))
        fin = load_finance_panels(Path(DATA_DIR) / "fund_cache" / "finance",
                                  bundle.panel.index, bundle.codes)
        n_extra = attach_panels(bundle, {**est, **fin}) if (est or fin) else 0
        if n_val or n_extra:
            panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
    except Exception:  # noqa: BLE001
        pass
    idx = bundle.close.index
    info = {"stocks": len(bundle.codes), "days": len(idx),
            "start": str(pd.Timestamp(idx[0]).date()),
            "end": str(pd.Timestamp(idx[-1]).date()),
            "source": "本地HS300后复权快照(data/exp_data)",
            "universe": "hs300_snapshot",
            "excluded": len(bundle.excluded)}
    # O3: 池画像 —— 用代码前缀分布客观判定面板实际属于哪个池
    # (600/601 大票占比 >35% = 沪深300 风格; 002/300/603 为主 = 中小票池)
    try:
        _pref = [str(c)[:3] for c in bundle.codes]
        _big = sum(1 for p in _pref if p in ("600", "601")) / max(len(_pref), 1)
        info["pool_profile"] = {
            "big_board_share": round(_big, 3),
            "style": "large_cap(hs300风格)" if _big > 0.35 else "mid_small_cap",
        }
    except Exception:  # noqa: BLE001
        pass
    return bundle, panel, info


def main():
    from certalpha.index_pit_v1 import POOLS
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prescreen", "confirm"], required=True)
    ap.add_argument("--factor-id", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--expression", required=True)
    ap.add_argument("--family", default="price_volume")
    ap.add_argument("--hypothesis", default="")
    ap.add_argument("--mechanism", default="")
    ap.add_argument("--factor-params-json", default="{}")
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--data-source", default="static",
                    choices=["static", "csmar"],
                    help="static=本地HS300快照(默认) | csmar=CSMAR日线世界(用户裁定 09-13, 禁 akshare)")
    ap.add_argument("--universe", default="zz1000",
                    choices=[*POOLS, "all"], help="CSMAR 股票池，新增指数仅用于聊天历史研究")
    ap.add_argument("--start-date", default="")
    ap.add_argument("--end-date", default="")
    ap.add_argument("--exclude", action="append", default=[],
                    help="排除证券/日期，如 002015 或 002015@2015-06-26:2015-06-26；可重复")
    ap.add_argument("--pchip-max-gap", type=int, default=3, choices=[0, 1, 2, 3],
                    help="行情短缺口 PCHIP 最大填补天数（1–3；0=关闭）")
    ap.add_argument("--confirm-profile", default="",
                    choices=["", "confirmation_pit_strict",
                             "confirmation_snapshot_padded"],
                    help="仅独立确证 worker 可传；必须与冻结合同一致")
    ap.add_argument("--prescreen-options-json", default="")
    ap.add_argument("--confirmation-job", default="")
    ap.add_argument("--paper-context-json", default="{}")
    from certalpha.evaluation_protocol import CHAT_HISTORY_REF, CHAT_HISTORY_NOTE, chat_history_window
    ap.add_argument("--chat-research-protocol", choices=[CHAT_HISTORY_REF])
    args = ap.parse_args()
    history_only = args.chat_research_protocol == CHAT_HISTORY_REF
    if not history_only and args.universe not in ("hs300", "a500", "zz1000", "all"):
        ap.error("该指数仅用于全区间历史研究")
    if history_only:
        from datetime import date
        if (args.mode != "prescreen" or args.demo or not args.start_date or args.prescreen_options_json
                or not chat_history_window(args.data_source, args.universe, args.end_date)
                or date.fromisoformat(args.start_date) >= date.fromisoformat(args.end_date)):
            ap.error("全区间历史研究须指定 CSMAR 十指数或全市场及有效的研究区间")
    from certalpha.paper_data_gate import check_paper_data
    try:
        paper_context = json.loads(args.paper_context_json)
        if not isinstance(paper_context, dict):
            raise ValueError("论文上下文须为对象")
        if paper_context.get("research_protocol") != args.chat_research_protocol:
            raise ValueError("聊天计划和执行器指定的研究协议不一致")
        paper_entry = {**paper_context, "expression": args.expression,
            "data_source": args.data_source, "universe": args.universe,
            "start_date": args.start_date, "end_date": args.end_date}
        paper_check = (check_paper_data(paper_entry, demo=args.demo, exploratory=True)
                       if args.mode == "prescreen" else {"allowed": True})
    except Exception as exc:
        paper_check = {"allowed": False, "reason": str(exc)}
    if not paper_check["allowed"]:
        print("##WS_RESULT## " + json.dumps({"status": "not_evaluated",
            "execution_state": "paper_data_unavailable", "evaluated": False,
            "reason": paper_check["reason"], "paper_data_check": paper_check,
            "metrics": {}}, ensure_ascii=False))
        return
    if args.mode == "prescreen":
        from certalpha.intent_probe import inspect_factor
        probe = inspect_factor({**paper_context, "expression":args.expression, "name":args.name,
            "hypothesis":args.hypothesis, "family":args.family, "mechanism":args.mechanism,
            "params":json.loads(args.factor_params_json)})
        if not probe["allowed"]:
            print("##WS_RESULT## " + json.dumps(dict(status="not_evaluated",execution_state="static_check_failed",
                error_class="FACTOR_INTENT_CHECK_FAILED", evaluated=False,reason=probe["reason"],intent_probe=probe,metrics={}),ensure_ascii=False))
            return
    from certalpha.prescreen_options import resolve_options
    selection = None
    if args.prescreen_options_json:
        if args.mode != "prescreen":
            ap.error("正式确认不可覆盖初筛参数")
        selection = resolve_options(json.loads(args.prescreen_options_json))

    # 确证轨只能由 scripts/confirmation_worker.py 在完成冻结合同、真实指纹、
    # 一次性 holdout capability 和审计登记后启动。普通网页/命令行直接调用
    # 本脚本不得读取封存区间，也不得产生可被标成 OOS 的结果。
    if args.mode == "confirm" and os.environ.get("CERTALPHA_CONFIRM_WORKER") != "1":
        blocked = {
            "status": "not_evaluated",
            "execution_state": "authorization_error",
            "error_class": "CONFIRM_WORKER_REQUIRED",
            "evaluated": False,
            "track": "unregistered",
            "reason": ("确证任务必须经独立 confirmation_worker 执行；"
                       "直接运行普通回测入口已拒绝，未读取 holdout"),
            "metrics": {},
        }
        print("##WS_RESULT## " + json.dumps(blocked, ensure_ascii=False))
        return
    if args.mode == "confirm" and not args.confirm_profile:
        print("##WS_RESULT## " + json.dumps({
            "status": "not_evaluated", "execution_state": "authorization_error",
            "error_class": "CONFIRM_PROFILE_REQUIRED", "evaluated": False,
            "track": "confirm_incomplete", "metrics": {},
            "reason": "独立 worker 未提供冻结 confirmation profile，拒绝读取 holdout",
        }, ensure_ascii=False))
        return

    strict_evidence = None
    frozen_contract = None
    if args.mode == "confirm":
        from certalpha.confirmation_runtime import load_and_verify_job
        from certalpha.confirmation_evidence import load_confirmation_evidence
        if not args.confirmation_job:
            raise ValueError("缺已核验冻结任务，禁止仅凭环境变量进入确证")
        _job, _ctx = load_and_verify_job(args.confirmation_job, repo_root=Path(__file__).resolve().parents[1])
        frozen_contract = _ctx["contract"]
        _execution = frozen_contract["execution"]
        for _key, _actual in {"expression": args.expression,
                              "factor_id": args.factor_id}.items():
            if _actual != str(frozen_contract.get(_key) or _job["hyp_id"]):
                raise ValueError(f"确证参数 {_key} 与冻结任务不一致")
        for _key in ("data_source", "universe", "start_date", "end_date"):
            if getattr(args, _key) != str(_execution[_key]):
                raise ValueError(f"确证参数 {_key} 与冻结任务不一致")
        if args.confirm_profile != _execution["profile"] or args.demo:
            raise ValueError("确证 profile 不一致或错误使用演示数据")
        strict_evidence = load_confirmation_evidence(frozen_contract, Path(__file__).resolve().parents[1])

    t0 = time.perf_counter()
    _live(args.workdir, "启动: 装载行情数据(快照较大时约10秒)", 5)
    from certalpha.spec import FactorSpec, LabelSpec
    from certalpha.evaluation_protocol import (
        assert_protocol_binding, bind_protocol, default_protocol_ref,
        get_protocol,
    )
    if args.mode == "prescreen":
        evaluation_protocol_ref = args.chat_research_protocol or default_protocol_ref("prescreen")
    elif args.confirm_profile == "confirmation_pit_strict":
        evaluation_protocol_ref = default_protocol_ref("confirm")
    else:
        # 快照补齐是单独登记的降级版本，不能冒充严格 PIT 默认协议。
        evaluation_protocol_ref = "workspace_confirm_snapshot@3.0.0"
    evaluation_protocol = get_protocol(evaluation_protocol_ref)
    _label_horizon = int(evaluation_protocol["label"]["horizon_trading_days"])
    _label_name = str(evaluation_protocol["label"]["name"])
    # 从表达式提取主窗口字面量作为参数族扰动对象(修复: 此前硬编码 window=21
    # 与表达式实际窗口不符, 导致 build_param_family_returns 无法 AST 绑定 → PBO 恒空)
    win = _dominant_window(args.expression) or 21
    factor_params = json.loads(args.factor_params_json)
    if not isinstance(factor_params, dict):
        raise ValueError('factor params must be an object')
    if 'trading_design' in factor_params:
        from certalpha.trading_design import validate_design
        strategy = validate_design(factor_params['trading_design'])
        if strategy['label_horizon_days'] != _label_horizon:
            raise ValueError('Strategy label horizon differs from registered evaluation protocol')
    spec = FactorSpec(
        factor_id=args.factor_id, hypothesis=args.hypothesis or args.name,
        economic_rationale=(args.hypothesis or args.name)
        + (f" ｜ 经济机制: {args.mechanism}" if args.mechanism else ""),
        expression=args.expression,
        params={"window": win, "family": args.family,
                "mechanism": args.mechanism, "source": "workspace_offline", **factor_params},
        operator_whitelist=["rank", "delay", "ts_mean", "ts_std", "ts_delta",
                            "corr", "slp", "abs", "ts_sum", "ts_max", "ts_min",
                            "ts_quantile", "ts_count", "ema", "sign", "ts_rank",
                            "idx_max", "idx_min", "resi", "rsquare", "wma"],
        label=LabelSpec(type=_label_name, horizon=_label_horizon),
    )

    if frozen_contract is not None:
        spec.params["direction"] = frozen_contract["expected_sign"]

    def _clip(panel, fwd):
        """按 --start-date/--end-date 截断面板与收益(兼容字符串/时间戳索引)。"""
        if not (args.start_date or args.end_date):
            return panel, fwd
        s = args.start_date or None
        e = args.end_date or None
        try:
            panel = panel.loc[s:e] if s or e else panel
            fwd = fwd.loc[panel.index] if fwd is not None else fwd
        except Exception:  # noqa: BLE001 — 日期过滤失败不阻塞主计算
            pass
        return panel, fwd

    metrics: dict = {}
    bundle = None  # synthetic runs have no corporate-action evidence
    result: dict = {"factor_id": args.factor_id, "name": args.name,
                    "expression": args.expression, "mode": args.mode,
                    "demo": bool(args.demo)}

    if paper_check.get("required"):
        result["paper_data_check"] = paper_check

    def _attach_evaluation_protocol(cfg, panel_, universe_type: str) -> dict:
        """生成不可静默覆盖的运行绑定，并把权威协议指纹装入编排配置。"""
        cfg.signal_version = f"{SIGNAL_VERSION}/{SCORE_VERSION}"
        identity = _fingerprints(cfg)
        universe_id = ("demo" if args.demo else args.universe)
        data_source = ("demo" if args.demo else args.data_source)
        binding = bind_protocol(
            evaluation_protocol_ref,
            universe_id=universe_id,
            universe_type=universe_type,
            data_source=data_source,
            date_start=str(panel_.index[0])[:10],
            date_end=str(panel_.index[-1])[:10],
            code_hash=str(identity.get("code") or ""),
            data_hash=str(identity.get("data") or getattr(cfg, "_ws_data_hash", "") or ""),
        )
        if selection is not None:
            from certalpha.evaluation_protocol import content_hash
            binding["runtime"]["prescreen_selection"] = selection
            binding["binding_hash"] = content_hash({k: v for k, v in binding.items() if k != "binding_hash"})
            cfg.prescreen_selection_hash = "" if selection["is_default_policy"] else selection["policy_hash"]
            result["prescreen_selection"] = selection
        assert_protocol_binding(binding, stage=args.mode)
        cfg.evaluation_protocol_ref = binding["protocol_ref"]
        cfg.evaluation_protocol_hash = binding["protocol_hash"]
        cfg.evaluation_binding_hash = binding["binding_hash"]
        cfg.protocol_tag = binding["protocol_ref"]
        result["evaluation_protocol"] = binding
        return binding
    # A500 于主协议挖掘截止日(2023-08-31)之后才正式发布。允许网页做
    # 发布后描述性回测，但绝不能把这段数据重新用于候选筛选、DSR 试验分母
    # 或待确认队列，否则会破坏冻结协议的封存边界。
    evaluation_only = (history_only or args.demo or
                       (args.data_source == "csmar" and args.universe == "a500"))
    if evaluation_only:
        if history_only:
            result.update(evaluation_only=True, research_scope=CHAT_HISTORY_REF,
                          research_scope_note=CHAT_HISTORY_NOTE)
        elif args.demo:
            result.update(
                evaluation_only=True,
                research_scope="synthetic_demo_only",
                research_scope_note=(
                    "本地合成演示；不计入探索试验台账，不进入待确认队列，"
                    "不作为任何真实市场证据"),
            )
        else:
            result.update(
                evaluation_only=True,
                research_scope="a500_post_launch_descriptive_backtest",
                research_scope_note=(
                    "中证A500发布后评价性回测；不计入探索试验台账，"
                    "不进入待确认队列，不作为冻结协议内预筛通过证据"
                ),
            )
    if args.data_source != "static":
        result["data_source"] = args.data_source
        result["universe"] = args.universe
    if args.start_date or args.end_date:
        result["date_range"] = {"start": args.start_date, "end": args.end_date}

    if args.mode == "prescreen":
        from certalpha.lookahead import detect_lookahead
        from certalpha.orchestrator import (OrchestratorConfig, compile_expression,
                                            protocol_hash)
        from certalpha.prescreen import (PrescreenThresholds, prescreen_with_ic,
                                        prescreen_evidence_state)

        # 黑名单: 用户主动标记不再复测 → 硬跳过
        if _is_blacklisted(args.expression):
            result.update(
                status="blacklisted",
                reason=("该因子已被加入黑名单, 不再复测"
                        f"(ast_hash={_ast_hash(args.expression)})"
                        "; 如需重测请在「历史结果」中移出黑名单"),
                ast_hash=_ast_hash(args.expression))
            metrics.update(blacklisted=True)
            result["metrics"] = metrics
            result["n_trials"] = _trial_count()
            result["elapsed_s"] = 0.0
            print("##WS_RESULT## " + json.dumps(result, ensure_ascii=False))
            return

        # 运行前去重(软化为提示): 同一表达式重复试验 → 记录次数但不阻断,
        # 用户换时间/指数重跑是合法新实验(仅提示历史重复次数)
        dup = _check_duplicate(args.expression, trial_kind="exploration")
        if dup:
            result["duplicate_note"] = {
                "ast_hash": dup["ast_hash"],
                "n_prior_trials": dup["n_prior_trials"],
                "last_icir": dup["last_icir"],
            }
            metrics["n_prior_trials"] = dup["n_prior_trials"]
            result["ast_hash"] = dup["ast_hash"]

        if args.demo:
            panel, fwd, data_info = _demo_panel()
            cfg = OrchestratorConfig(workdir=args.workdir)
            cfg._ws_data_hash = "demo-synthetic"
            cfg._ws_protocol_name = "offline_demo"
            fwd_timing = "next_open (synthetic demo)"
            _ps_mask, _ps_mask_info = None, {"enabled": False,
                                             "reason": "演示面板", "universe_type": ""}
        else:
            # Bound CSMAR source query as well as label construction to the mining window.
            import pandas as pd
            query_end=args.end_date
            if args.data_source=="csmar" and not evaluation_only:
                from certalpha.holdout import MINING_END
                if not args.start_date or pd.Timestamp(args.start_date)<=pd.Timestamp(MINING_END):
                    query_end=str(min(pd.Timestamp(args.end_date or MINING_END),pd.Timestamp(MINING_END)).date())
                else:
                    result.update(status="not_evaluated",execution_state="data_error",error_class="DATE_RANGE_OUTSIDE_MINING",
                                  reason="日期区间位于挖掘期之后，未读取数据",evaluated=False,metrics={})
                    print("##WS_RESULT## " + json.dumps(result,ensure_ascii=False));return
            bundle, panel, data_info = _real_panel(
                data_source=args.data_source, start_date=args.start_date,
                end_date=query_end, universe=args.universe,expression=args.expression,
                exclude=args.exclude, pchip_max_gap=args.pchip_max_gap,
                **({"history_only": True} if history_only else {}),
                **({"paper_inspired": True} if paper_check.get("status") == "paper_inspired" else {}))
            # 时间轴切割(2026-09-08): 挖掘段预筛同样吃按日 PIT mask ——
            # 评估截面 = 当日真实成分(幸存名单按纳入日期逐期生效),
            # 杜绝"用今天才知道的成分挖历史信号"。
            _ps_mask, _ps_mask_info = _resolve_universe_mask(bundle)
            if args.data_source == "csmar":
                _ps_mask_info["universe_type"] = data_info["universe_type"]
            from certalpha._paths import CACHE_DIR
            from certalpha import manifests as mf
            from certalpha.panel_loader import build_fwd_returns
            close = bundle.close[bundle.codes]
            fwd = build_fwd_returns(close, _label_horizon, open_=bundle.open_[bundle.codes],
                                    timing="next_open")
            cfg = OrchestratorConfig(workdir=args.workdir)
            if args.data_source == "csmar":
                from certalpha.csmar_loader import CSMAR_DIR, csmar_data_anchor
                cfg._ws_data_hash = "csmar:" + csmar_data_anchor()
                cfg._ws_data_root = str(CSMAR_DIR)
                cfg._ws_follow_data_directory_links = True
                cfg._ws_data_scope = "all recognized files under data_csmar"
                cfg._ws_protocol_name = CHAT_HISTORY_REF if history_only else "workspace_prescreen_csmar"
            else:
                cfg._ws_data_hash = mf.data_manifest_hash(CACHE_DIR)
                cfg._ws_data_root = str(CACHE_DIR)
                cfg._ws_data_scope = "all recognized files under cache data root"
                cfg._ws_protocol_name = "workspace_prescreen"
            fwd_timing = "next_open"
        panel, fwd = _clip(panel, fwd)
        # 时间轴切割(2026-09-08 用户令, 硬性): 挖掘段截断至 2023-08-31 ——
        # 预筛/评估在物理上看不见 2023-09 之后任何数据, 消除"边挖边看尾巴"。
        # A500 和聊天全区间历史研究是显式 evaluation_only 例外，且下方不记
        # trial、不写 DSR observation、不进待确认队列，因此不构成重新选因子。
        try:
            from certalpha.holdout import MINING_END
            if (not evaluation_only and len(panel)
                    and str(panel.index[-1])[:10] > MINING_END):
                panel = panel.loc[:MINING_END]
                fwd = fwd.loc[panel.index] if fwd is not None else fwd
                result["mining_truncated_at"] = MINING_END
                data_info["mining_truncated_at"] = MINING_END
            elif evaluation_only:
                data_info["research_role"] = CHAT_HISTORY_REF if history_only else "post_launch_descriptive_backtest"
                data_info["eligible_for_candidate_selection"] = False
        except Exception as e:  # noqa: BLE001 — 截断失败必须报警而非静默放行
            result["mining_truncate_error"] = f"{type(e).__name__}:{str(e)[:120]}"
        if (not evaluation_only or history_only) and len(panel):
            # Rebuild *after* clipping so the final h labels cannot reach sealed prices.
            if history_only:
                if (str(panel.index.min())[:10] < args.start_date or str(panel.index.max())[:10] > args.end_date
                        or data_info.get("universe") != args.universe or _ps_mask is None):
                    raise ValueError("历史研究的实际面板超出批准范围或缺少每日股票池")
            elif str(panel.index.max())[:10] > MINING_END:
                raise ValueError("Exploration panel exceeds mining cutoff")
            fwd = build_fwd_returns(close.reindex(panel.index), _label_horizon,
                open_=bundle.open_[bundle.codes].reindex(panel.index), timing="next_open")
            data_info.update(start=str(panel.index.min())[:10], end=str(panel.index.max())[:10])
        result["data"] = data_info
        # 运行状态机 P0: 显式区间落在封存段后，物理截断会得到空面板。
        # 这不是因子经济失败，不得编译、记 trial 或训练搜索器。
        if len(panel) == 0 or fwd is None or len(fwd) == 0:
            _outside = bool(args.start_date and result.get("mining_truncated_at"))
            _ec = "DATE_RANGE_OUTSIDE_MINING" if _outside else "DATE_RANGE_EMPTY"
            result.update(
                status="not_evaluated",
                execution_state="data_error",
                error_class=_ec,
                evaluated=False,
                reason=(
                    "请求日期区间经挖掘期/封存边界裁剪后为空；本次未执行因子评价、"
                    "未登记为拒绝结果、未消耗有效试验预算"
                ),
            )
            result["metrics"] = metrics
            result["fingerprints"] = _fingerprints(cfg)
            result["n_trials"] = _trial_count()
            result["elapsed_s"] = round(time.perf_counter() - t0, 1)
            _live(args.workdir, "未评价(日期区间为空)", 99)
            print("##WS_RESULT## " + json.dumps(result, ensure_ascii=False))
            return
        paper_check = check_paper_data(paper_entry, panel=panel, demo=args.demo, exploratory=True)
        result["paper_data_check"] = paper_check
        _attach_pchip_report(result, paper_check, data_info, args.workdir)
        if not paper_check["allowed"]:
            result.update(status="not_evaluated", execution_state="paper_data_unavailable",
                          evaluated=False, reason=paper_check["reason"], metrics={})
            print("##WS_RESULT## " + json.dumps(result, ensure_ascii=False))
            return
        exclusions = data_info.get("financial_exclusions") or []
        if paper_check.get("status") == "paper_inspired" and exclusions:
            codes = sorted({item["code"] for item in exclusions})
            paper_check["financial_exclusion_count"] = len(exclusions)
            paper_check["financial_exclusion_codes"] = codes
            paper_check["limitations"].append(
                f"财务版本检查发现 {len(exclusions)} 条时点异常，涉及 {len(codes)} 只股票"
                f"（{'、'.join(codes[:8])}{'等' if len(codes)>8 else ''}）。"
                "从各股首个异常时点起，财务字段按缺失处理。跨字段检查也可能减少本次有效样本。")
            Path(args.workdir, "financial_exclusions.json").write_text(
                json.dumps(exclusions, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        Path(args.workdir, "paper_data_check.json").write_text(
            json.dumps(paper_check, ensure_ascii=False, indent=2), encoding="utf-8")
        # Labels were built before date clipping. Never use their last h rows:
        # those outcomes may lie beyond the frozen evaluation boundary.
        from certalpha.panel_loader import restrict_forward_returns
        fwd = restrict_forward_returns(fwd, panel.index, _label_horizon)
        # O3: 名实校验 —— 因子名声称的池与实际数据池不符时当场警告(不阻塞)
        _uc = _check_universe_claim(args.name or args.factor_id,
                                    args.expression, data_info)
        if _uc:
            result["universe_warning"] = _uc
        result["fwd_timing"] = fwd_timing

        # 预筛阈值只从注册协议派生；脚本不再保留第二套默认值。
        _ptype = ("synthetic" if args.demo else
                  "post_launch_descriptive" if evaluation_only and not history_only else
                  str((_ps_mask_info or {}).get("universe_type") or
                      getattr(locals().get("bundle", None), "universe_type", "") or "none"))
        from certalpha.evaluation_protocol import prescreen_thresholds_from_binding
        _binding = _attach_evaluation_protocol(cfg, panel, _ptype)
        cfg.prescreen = prescreen_thresholds_from_binding(_binding)

        ast_hash = _ast_hash(args.expression)
        phash = protocol_hash(cfg)

        _live(args.workdir, "因子表达式编译", 18)
        try:
            factor_fn = compile_expression(spec, panel)
        except Exception as e:  # noqa: BLE001 — 编译失败转清晰拒绝而非崩溃
            metrics.update(compile_error=f"{type(e).__name__}: {str(e)[:200]}")
            result.update(
                status="not_evaluated",
                execution_state="static_check_failed",
                error_class="EXPRESSION_COMPILE_FAILED",
                evaluated=False,
                reason=f"表达式编译失败，未进入评价: {type(e).__name__}: {str(e)[:160]}")
            result["metrics"] = metrics
            result["ast_hash"] = ast_hash
            result["protocol_hash"] = phash
            result["fingerprints"] = _fingerprints(cfg)
            result["n_trials"] = _trial_count()
            result["elapsed_s"] = round(time.perf_counter() - t0, 1)
            _live(args.workdir, "完成(表达式编译失败)", 99)
            print("##WS_RESULT## " + json.dumps(result, ensure_ascii=False))
            return
        # 数据可用性裁剪(优化): 因子定义窗口晚于面板起点时裁窗, coverage 不惩罚数据边界
        inspired = paper_check.get("status") == "paper_inspired"
        missing = {} if inspired else None
        require_complete_backtest_inputs(panel, fwd, hold=int(spec.label.horizon),
            expression=args.expression, universe_mask=_ps_mask, missing_counts=missing)
        if inspired:
            paper_check["missing_counts"] = missing
            details = "、".join(f"{field} 缺 {n:,} 个股票日" for field, n in missing.items() if n)
            if details:
                paper_check["limitations"].append(
                    f"每日真实成分范围内，{details}。IC 仅按信号和到期收益都有效的观测计算。")
        panel = with_membership(panel, _ps_mask)
        try:
            lr = detect_lookahead(factor_fn, panel)
        except (NameError, ValueError) as e:
            # 字段/对齐错误属于数据失败，不是因子经济拒绝，也不计 trial。
            _msg = f"{type(e).__name__}: {str(e)[:200]}"
            _ec = ("OUTPUT_ALIGNMENT_FAILED" if "日期无法对齐" in _msg
                   else "FIELD_NOT_MOUNTED")
            metrics.update(compile_error=f"{type(e).__name__}: {str(e)[:200]}")
            result.update(status="not_evaluated",
                          execution_state="data_error",
                          error_class=_ec,
                          evaluated=False,
                          reason=f"字段未挂载/求值失败，未进入评价: {type(e).__name__}: {str(e)[:160]}")
            result["metrics"] = metrics
            result["ast_hash"] = ast_hash
            result["protocol_hash"] = phash
            result["fingerprints"] = _fingerprints(cfg)
            result["n_trials"] = _trial_count()
            result["elapsed_s"] = round(time.perf_counter() - t0, 1)
            _live(args.workdir, "完成(字段未挂载)", 99)
            print("##WS_RESULT## " + json.dumps(result, ensure_ascii=False))
            return
        metrics["lookahead"] = bool(lr["lookahead"])
        if lr["lookahead"]:
            result.update(status="not_evaluated",
                          execution_state="static_check_failed",
                          error_class="LOOKAHEAD_DETECTED",
                          evaluated=False,
                          reason=f"前视检测拦截，未进入评价: {lr['violations'][:1]}")
        else:
            _probe = factor_fn(panel)
            input_panel, input_returns = panel, fwd
            input_days = len(panel)
            panel, fwd, _probe, _ps_mask = _prescreen_window(
                panel, fwd, _probe, _ps_mask, metadata=data_info)
            metrics["warmup_days"] = input_days - len(panel)
            metrics["eval_window_start"] = result["eval_window_start"] = str(panel.index[0])[:10]
            if metrics["warmup_days"]:
                _binding = _attach_evaluation_protocol(cfg, panel, _ptype)
                cfg.prescreen = prescreen_thresholds_from_binding(_binding)
                phash = protocol_hash(cfg)
            _same_index = bool(getattr(_probe, "index", None) is not None
                               and _probe.index.equals(panel.index))
            _valid_rows = data_info["signal_window"]["valid_rows"]
            if not _same_index or _valid_rows == 0:
                _ec = ("OUTPUT_ALIGNMENT_FAILED" if not _same_index
                       else "INSUFFICIENT_EVALUABLE_ROWS")
                result.update(
                    status="not_evaluated", execution_state="data_error",
                    error_class=_ec, evaluated=False,
                    reason=("因子输出与面板索引不一致，未进入评价"
                            if not _same_index else
                            "因子在当前区间没有足够可评价截面，未进入评价"),
                )
                result["metrics"] = metrics
                result["ast_hash"] = ast_hash
                result["protocol_hash"] = phash
                result["fingerprints"] = _fingerprints(cfg)
                result["n_trials"] = _trial_count()
                result["elapsed_s"] = round(time.perf_counter() - t0, 1)
                _live(args.workdir, "未评价(因子输出不可评价)", 99)
                print("##WS_RESULT## " + json.dumps(result, ensure_ascii=False))
                return
            th = cfg.prescreen
            if not evaluation_only:
                from certalpha.prescreen_search import register
                scope = dict(schema='development-search/v1', data_source=args.data_source,
                             universe=data_info.get('universe') or args.universe, start=args.start_date, end=args.end_date,
                             protocol=evaluation_protocol_ref, horizon=_label_horizon,
                             costs=default_protocol_ref('portfolio'),
                             selection=(selection or resolve_options())['policy_hash'])
                result['search_registration'] = register(args.workdir, scope, args.expression, spec.params)
            sign = selection_sign(spec.params)
            _scores = _probe * sign
            layers = [] if inspired else None
            pr, calendar_ic = prescreen_with_ic(lambda _: _scores, panel, fwd, thresholds=th,
                                                universe_mask=_ps_mask, exploration_layers=layers)
            metrics.update(score_metadata(spec.params, pr))
            # The campaign, HAC and archived v1 panels consume raw formula IC.
            # Spearman(-x, y) = -Spearman(x, y), including average ranks for ties.
            raw_calendar_ic = calendar_ic * sign
            metrics["rankic_days"] = int(calendar_ic.count())
            if inspired:
                _checked_chart = _exploration_chart(args.workdir, calendar_ic, layers,
                                                     _label_horizon, paper_check, metrics)
            else:
                _checked_chart = _chart_series(lambda p: _scores, panel, fwd, args.workdir,
                    hold=int(spec.label.horizon), universe_mask=_ps_mask, expression=args.expression,
                    calendar_ic=calendar_ic)
            from certalpha.portfolio_execution import safe_portfolio_execution
            liquidity_history = input_panel.iloc[:metrics["warmup_days"]].tail(20)
            _live(args.workdir, "组合模拟与交易费用核算", 65)
            result["portfolio_execution"] = safe_portfolio_execution(
                _scores, panel, corporate_actions=getattr(locals().get("bundle"), "corporate_actions", None),
                history_panel=liquidity_history,
                trading_design=spec.params.get('trading_design'),
                **({"exploratory_history": True} if inspired else {}))
            execution_complete = result["portfolio_execution"].get("status") == "COMPUTED"
            if not inspired:
                require_execution_evidence(result["portfolio_execution"])
            else:
                execution = result["portfolio_execution"].get("execution") or {}
                history = execution.get("impact_history") or {}
                amount_checks = execution.get("research_amount_checks") or []
                if amount_checks:
                    paper_check["amount_checks"] = amount_checks
                    sample = "、".join(f"{v['date']} {v['instrument']}" for v in amount_checks[:3])
                    paper_check["limitations"].append(
                        f"{len(amount_checks)} 个股票日的成交均价与收盘价相差超过 20%（{sample}）。"
                        "成交额除以成交量得到的均价在日内高低价之间，模拟沿用原成交额。")
                estimates = execution.get("research_fractional_events") or []
                if estimates:
                    example = estimates[0]
                    paper_check["fractional_events"] = len(estimates)
                    paper_check["limitations"].append(
                        f"模拟中有 {len(estimates)} 次送转缺少账户零碎股处置记录，按整股向下取整，"
                        f"不计尾数补款。例如 {example['date']} 的 {example['instrument']} 采用 "
                        f"{example['quantity_lower_bound']:,} 股。实际到账和收益可能不同。")
                if history.get("warmup_suspended_cells"):
                    paper_check["limitations"].append(
                        f"流动性预热期有 {history['warmup_suspended_cells']} 个股票日有停牌记录且无行情。"
                        "保留缺失，冲击成本仅使用实际观测，历史不足时沿用协议上限。")
                if not execution_complete:
                    why = result["portfolio_execution"].get("reason") or "缺少完整成交证据"
                    paper_check["limitations"].append(
                        f"组合模拟未取得完整成交账本（{why}）。仅报告因子检验，不发布残缺区间的净值和收益。")
            if inspired and execution_complete:
                # Do not launch the extra industry/size counterfactual portfolios
                # as part of a single paper-inspired experiment.
                from certalpha.style_evidence import unavailable
                result["style_attribution"] = unavailable("本次只回测指定的选股组合，未另跑行业与市值中性组合。")
                paper_check["limitations"].append("未另跑行业与市值中性组合，无法排除风格暴露影响。")
                boundary = result["portfolio_execution"].get("claim_boundary")
                if boundary:
                    paper_check["limitations"].append(boundary)
            elif not args.demo and not evaluation_only and execution_complete:
                from certalpha.style_evidence import for_run
                _live(args.workdir, "行业与流通市值归因：同样本组合重放", 82)
                result["style_attribution"] = for_run(
                    _scores, panel, getattr(bundle, "corporate_actions", None),
                    spec.params.get("trading_design"), result["portfolio_execution"], args.data_source,
                    history_panel=liquidity_history)
            if inspired:
                Path(args.workdir, "paper_data_check.json").write_text(
                    json.dumps(paper_check, ensure_ascii=False, indent=2), encoding="utf-8")
            # 只有编译、数据可用性、前视检查全部通过后，才形成真实评价试验。
            # 工程错误/静态失败不会进入 DSR 分母或智能搜索训练样本。
            if not evaluation_only:
                result["trial_id"] = _record_prescreen_trial(spec, phash, ast_hash)
            # 修复: 统一文档契约阈值(0.02/0.3/0.8), 不再对真实数据放松到 0.01/0.05
            if not evaluation_only and pr.icir_valid:
                from certalpha.branch_memory import feedback_record, scope_key
                result['research_memory'] = feedback_record(pr,panel.index,_label_horizon,
                    scope_key(args.data_source,data_info['universe'],selection))
                if result["research_memory"] and not args.demo:
                    from certalpha.paired_evidence import save_panel
                    result["research_memory"]["sample"] = save_panel(
                        args.workdir, _probe, fwd, _ps_mask, calendar_ic=raw_calendar_ic)
                    plan_file = Path(args.workdir) / "branch_plan.json"
                    if plan_file.is_file():
                        from certalpha.paired_evidence import replay_branch
                        try:
                            plan = json.loads(plan_file.read_bytes())
                            if plan.get("baseline") and plan.get("edit"):
                                result["branch_replay"] = replay_branch(
                                    plan, spec, input_panel, input_returns, _probe,
                                    getattr(bundle, "corporate_actions", None), folder=args.workdir, top_n=th.turnover_n_top)
                                result["branch_replay"]["child_panel_sha256"] = result["research_memory"]["sample"]["sha256"]
                        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
                            result["branch_replay"] = {"error":str(exc)[:240]}
            result["evaluation_state"] = prescreen_evidence_state(pr)
            result["universe_mask"] = _ps_mask_info
            # Both accepted and rejected evaluable candidates retain the same evidence.
            from certalpha.portfolio_execution import safe_portfolio_execution
            from certalpha.statistical_validation import InferencePolicy, statistical_report
            cohort, gap = {}, ''
            journal = result["portfolio_execution"].get("trade_journal") if execution_complete else None
            if not evaluation_only or history_only:
                from certalpha.portfolio_evaluation import index_inputs
                result['evaluation_inputs'] = index_inputs(data_info, result['portfolio_execution'])
            if not evaluation_only:
                from certalpha.prescreen_search import campaign, observe
                observation = observe(raw_calendar_ic, journal)
                result['search_observation'] = observation
                cohort, gap = campaign(args.workdir, result['search_registration'], observation, journal)
            result["statistical_report"] = statistical_report(
                raw_calendar_ic,
                direction=spec.params.get("direction"),
                policy=InferencePolicy(horizon=int(spec.label.horizon)),
                journal=journal, **cohort)
            if gap:
                for key in ('fdr', 'bonferroni', 'dsr', 'pbo', 'reality_check'):
                    result["statistical_report"][key]['reason'] = gap
            if cohort:
                result["statistical_report"]['development_roster'] = cohort['roster']
            journal = journal or {}
            inferred = result["statistical_report"]["ic"]
            data_info["signal_quality"] = {
                "first_fill": next((d["date"] for d in journal.get("daily", [])
                                    if d.get("fill_count", 0) > 0), None),
                "daily_ic_days": metrics["rankic_days"],
                "ic_consistent": (
                    bool(pr.mean_rankic == round(inferred["mean"], 5)
                         and metrics["raw_rankic"] == round(inferred["raw_mean"], 5)
                         and metrics["rankic_days"] == inferred.get("n"))
                    if pr.icir_valid and inferred.get("mean") is not None else None),
            }
            if not evaluation_only and pr.icir_valid:
                _record_prescreen_observation(spec, pr.icir, phash, ast_hash, result["trial_id"])
            # 换手指标与闸门口径一致(Top-30 等权组合, pr.turnover 即闸门口径)
            turnover_days = pr.turnover_detail.get("n_valid_days", 0)
            metrics["turnover"] = pr.turnover if turnover_days else None
            if result.get("research_memory") and turnover_days == len(panel.index):
                from certalpha.evaluation_protocol import content_hash
                result["research_memory"]["branch_turnover"] = {
                    "value":pr.turnover, "definition":{"method":"prescreen_top_n_daily_one_way_v1",
                    "unit":"fraction", "top_n":th.turnover_n_top,
                    "start":str(panel.index[0])[:10],"end":str(panel.index[-1])[:10],
                    "dates_hash":content_hash([str(d)[:10] for d in panel.index])}}

            metrics.update(rankic=pr.mean_rankic, icir=pr.icir,
                           coverage=pr.coverage,
                           cs_autocorr=pr.cs_autocorr,
                           monthly_ic_pos_share=pr.monthly_ic_pos_share,
                           n_months=pr.n_months,
                           # 新增检验指标: 区分度(分组单调性/严格单调) + 实操性(年化换手率)
                           monotonicity=pr.monotonicity if pr.group_means else None,
                           strict_monotonic=bool(pr.strict_monotonic),
                           group_means=pr.group_means or None,
                           top_bottom_spread=pr.top_bottom_spread if pr.group_means else None,
                           annual_turnover=pr.annual_turnover if pr.annual_turnover else None,
                           # 读数升级 #4/#5: 单调性置换检验 p 值 + 信号半衰期 + 自相关曲线
                           monotonicity_pvalue=getattr(pr, "monotonicity_pvalue", None),
                           signal_halflife_days=getattr(pr, "signal_halflife_days", None),
                           autocorr_lags=getattr(pr, "autocorr_lags", None) or None)
            # Paper research uses the requested ledger and fixed groups only.
            if not inspired:
                # 旧描述性诊断，不能作为正式收益或与外部平台直接可比的证据。
                try:
                    from certalpha.orchestrator import platform_style_metrics
                    # F2 开关: CERTALPHA_NO_IMPACT=1 → impact_k=0 (关冲击成本,
                    # 用于对照组拆解冲击成本效应 vs 幸存者池效应)
                    _psm = platform_style_metrics(
                        _scores, panel,
                        history_panel=liquidity_history,
                        impact_k=0.0 if os.environ.get("CERTALPHA_NO_IMPACT") else 0.5,
                        universe_mask=_ps_mask)
                    if _psm:
                        result["platform_replica"] = _psm
                except Exception:  # noqa: BLE001 — 读数失败不阻塞预筛
                    pass
            if history_only:
                metrics["descriptive_threshold_passed"] = bool(pr.passed)
                result.update(status="needs_revision", reason=CHAT_HISTORY_NOTE)
                if result["evaluation_state"] == "insufficient":
                    result.update(status="not_evaluated", execution_state="insufficient_evidence",
                                  evaluated=False, error_class="INSUFFICIENT_VALID_DAYS",
                                  reason="历史研究有效截面日不足，未作评价")
            elif evaluation_only:
                metrics["descriptive_threshold_passed"] = bool(pr.passed)
                result.update(
                    status="needs_revision",
                    reason=(
                        ("本地合成演示完成；描述性阈值" if args.demo else
                         "中证A500发布后评价回测完成；描述性阈值") +
                        f"{'达到' if pr.passed else '未达到'}。该结果不计入探索试验台账、"
                        "不进入待确认队列，也不构成冻结协议内预筛结论"
                    ),
                )
            elif result["evaluation_state"] == "insufficient":
                result.update(status="not_evaluated", execution_state="insufficient_evidence",
                              evaluated=False, error_class="INSUFFICIENT_VALID_DAYS",
                              reason="有效截面日不足，证据不足；不判定因子失败")
            elif pr.passed and paper_check.get("required"):
                result.update(status="success", reason="论文启发的探索性回测完成，达到本次预筛阈值。")
            elif pr.passed:
                # 自主候选沿用原有队列。
                _append_pending(args.workdir, {
                    "trial_id": result["trial_id"],
                    "factor_id": args.factor_id, "name": args.name,
                    "expression": args.expression, "family": args.family,
                    "direction": spec.params.get("direction"),
                    "hypothesis": args.hypothesis, "mechanism": args.mechanism,
                    "ast_hash": ast_hash, "rankic": pr.mean_rankic,
                    "icir": pr.icir, "coverage": pr.coverage,
                    "queued_at": _now_ts(), "mode": "prescreen",
                    "protocol_hash": phash,
                    "prescreen_selection": selection,
                    "formal_acceptance": False,
                })
                result.update(status="success",
                              reason="预筛通过(已进入待确认队列; 不代表未来收益)")
            else:
                result.update(status="rejected",
                              reason="预筛拒绝: " + "; ".join(pr.failures[:3]))
            if result["status"] in {"success", "rejected", "needs_revision"}:
                result.update(execution_state="succeeded", evaluated=True)
            cfg._ws_prescreen = {"thresholds": [th.min_abs_rankic, th.min_icir,
                                                th.min_coverage]}
            _live(args.workdir, "整理因子统计与回测报告", 92)
            result["series"], result["chart"] = _checked_chart
        result["ast_hash"] = ast_hash
        result["protocol_hash"] = phash
    else:
        from certalpha.orchestrator import (Orchestrator, OrchestratorConfig,
                                            compile_expression, config_from_profile)

        # 黑名单: 用户主动标记不再复测 → 硬跳过
        if _is_blacklisted(args.expression):
            result.update(
                status="blacklisted",
                reason=("该因子已被加入黑名单, 不再复测"
                        f"(ast_hash={_ast_hash(args.expression)})"
                        "; 如需重测请在「历史结果」中移出黑名单"),
                ast_hash=_ast_hash(args.expression))
            metrics.update(blacklisted=True)
            result["metrics"] = metrics
            result["n_trials"] = _trial_count()
            result["elapsed_s"] = 0.0
            print("##WS_RESULT## " + json.dumps(result, ensure_ascii=False))
            return

        # 确认去重(软化为提示): 记录历史次数但不阻断 —— 换时间/指数重跑合法
        dup = _check_duplicate(args.expression, trial_kind="confirmatory")
        if dup:
            result["duplicate_note"] = {
                "ast_hash": dup["ast_hash"],
                "n_prior_trials": dup["n_prior_trials"],
                "last_icir": dup["last_icir"],
            }
            metrics["n_prior_trials"] = dup["n_prior_trials"]
            result["ast_hash"] = dup["ast_hash"]

        if args.demo:
            panel, fwd, data_info = _demo_panel()
            universe_mask = None
        else:
            bundle, panel, data_info = _real_panel(
                data_source=args.data_source, start_date=args.start_date,
                end_date=args.end_date, universe=args.universe, exclude=args.exclude,
                pchip_max_gap=args.pchip_max_gap)
            from certalpha.panel_loader import build_fwd_returns
            close = bundle.close[bundle.codes]
            fwd = build_fwd_returns(close, _label_horizon, open_=bundle.open_[bundle.codes],
                                    timing="next_open")
            universe_mask = None
            _attach_pchip_report(result, paper_check, data_info, args.workdir)
        panel, fwd = _clip(panel, fwd)
        if len(panel) == 0 or fwd is None or len(fwd) == 0:
            result.update(
                status="not_evaluated", execution_state="data_error",
                error_class="DATE_RANGE_EMPTY", evaluated=False,
                reason="确认检验日期区间为空；未执行评价、未形成研究拒绝",
            )
            result["data"] = data_info
            result["metrics"] = metrics
            result["n_trials"] = _trial_count()
            result["elapsed_s"] = round(time.perf_counter() - t0, 1)
            _live(args.workdir, "未评价(确认区间为空)", 99)
            print("##WS_RESULT## " + json.dumps(result, ensure_ascii=False))
            return
        from certalpha.panel_loader import restrict_forward_returns
        fwd = restrict_forward_returns(fwd, panel.index, _label_horizon)
        # 数据可用性裁剪(与 prescreen 路径一致): 因子定义窗口晚于面板起点时裁窗,
        # 在 holdout 切点计算之前执行 → holdout 落在因子有效窗内
        try:
            _fn_probe = compile_expression(spec, panel)
            _pre_mask, _ = _resolve_universe_mask(bundle) if not args.demo else (None, {})
            require_complete_backtest_inputs(panel, fwd, hold=int(spec.label.horizon),
                expression=args.expression, universe_mask=_pre_mask)
            # Prefix replay must see the same warmup inputs as production.
            _history = with_membership(panel, _pre_mask)
            _history_labels = fwd
            panel, fwd, _confirm_scores, _ = _prescreen_window(
                _history, fwd, _fn_probe(_history), _pre_mask, metadata=data_info)
            metrics["warmup_days"] = len(_history) - len(panel)
            metrics["eval_window_start"] = result["eval_window_start"] = str(panel.index[0])[:10]
        except BacktestDataGapError:
            raise
        except Exception as e:  # noqa: BLE001
            result.update(
                status="not_evaluated",
                execution_state="static_check_failed",
                error_class="EXPRESSION_COMPILE_FAILED",
                evaluated=False,
                reason=f"确认前表达式编译失败，未进入评价: {type(e).__name__}: {str(e)[:160]}",
            )
            result["data"] = data_info
            result["metrics"] = metrics
            result["n_trials"] = _trial_count()
            result["elapsed_s"] = round(time.perf_counter() - t0, 1)
            _live(args.workdir, "未评价(确认表达式编译失败)", 99)
            print("##WS_RESULT## " + json.dumps(result, ensure_ascii=False))
            return
        # 正式确认使用固定封存切点；不得按所选区间动态换尾部。
        try:
            holdout_start = _dynamic_holdout(panel, args.start_date, args.end_date)
        except ValueError as e:
            result.update(
                status="not_evaluated", execution_state="data_error",
                error_class="DATE_RANGE_OUTSIDE_MINING", evaluated=False,
                reason=f"确认区间不满足冻结协议，未进入评价: {str(e)[:200]}",
            )
            result["data"] = data_info
            result["metrics"] = metrics
            result["n_trials"] = _trial_count()
            result["elapsed_s"] = round(time.perf_counter() - t0, 1)
            _live(args.workdir, "未评价(确认区间不合规)", 99)
            print("##WS_RESULT## " + json.dumps(result, ensure_ascii=False))
            return
        if args.demo:
            cfg = OrchestratorConfig(workdir=args.workdir)
            cfg._ws_data_hash = "demo-synthetic"
            cfg._ws_protocol_name = "offline_demo_confirm"
        else:
            from certalpha._paths import CACHE_DIR
            from certalpha import manifests as mf
            # O4+时间轴切割(2026-09-08): 按日 universe_mask 条件启用 ——
            # ≥2 期 PIT 成分快照或退市存活 mask 已并入(与 prescreen 路径共用
            # _resolve_universe_mask, 两路口径必须一字不差)。
            universe_mask, _mi = _resolve_universe_mask(bundle)
            _use_mask = _mi["enabled"]
            result["universe_mask"] = _mi
            expected_universe_type = (
                "point_in_time" if args.confirm_profile == "confirmation_pit_strict"
                else "snapshot_padded")
            actual_universe_type = str(getattr(bundle, "universe_type", "") or "")
            if actual_universe_type != expected_universe_type:
                result.update(
                    status="not_evaluated", execution_state="data_error",
                    error_class="CONFIRM_UNIVERSE_TYPE_MISMATCH", evaluated=False,
                    reason=(f"冻结 profile 要求 universe_type={expected_universe_type}，"
                            f"实际={actual_universe_type or 'unknown'}；禁止自动降级"),
                )
                result["data"] = data_info
                result["metrics"] = metrics
                result["n_trials"] = _trial_count()
                result["elapsed_s"] = round(time.perf_counter() - t0, 1)
                print("##WS_RESULT## " + json.dumps(result, ensure_ascii=False))
                return
            if not _use_mask:
                result.update(
                    status="not_evaluated", execution_state="data_error",
                    error_class="CONFIRM_PIT_MASK_UNAVAILABLE", evaluated=False,
                    reason="冻结确证 profile 要求按日股票池/退市 mask，实际数据未提供；禁止关闭后降级运行",
                )
                result["data"] = data_info
                result["metrics"] = metrics
                result["n_trials"] = _trial_count()
                result["elapsed_s"] = round(time.perf_counter() - t0, 1)
                print("##WS_RESULT## " + json.dumps(result, ensure_ascii=False))
                return
            cfg = config_from_profile(
                args.confirm_profile, workdir=args.workdir,
                holdout_start=holdout_start, use_universe_mask=True)
            # 证书如实标注面板真实 PIT 类型(旧版恒为 profile 默认
            # snapshot_padded, 真 PIT 数据被低报)
            cfg.universe_type = getattr(bundle, "universe_type",
                                        cfg.universe_type)
            # G2(2026-09-08 第三轮审计): registry/seal 的 data_hash 必须是
            # **实际装载面板**的指纹 —— csmar 路径用 data_csmar 内容锚(逐片
            # sha256 聚合), static 路径用 exp_data 目录级指纹。旧口径下换整个
            # 数据集 data_hash 不变, "同数据版本"语义是假的。
            try:
                from certalpha.panel_loader import panel_data_hash as _pdh
                if args.data_source == "csmar":
                    from certalpha.csmar_loader import csmar_data_anchor
                    cfg.seal_data_hash = csmar_data_anchor()
                else:
                    _cache_dir = (bundle.meta or {}).get("cache_dir") or ""
                    cfg.seal_data_hash = _pdh(_cache_dir) if _cache_dir else ""
                result["seal_data_hash"] = cfg.seal_data_hash[:16]
            except Exception:  # noqa: BLE001 — 指纹失败回退旧口径不阻塞
                cfg.seal_data_hash = ""
            if args.data_source == "csmar":
                from certalpha.csmar_loader import CSMAR_DIR, csmar_data_anchor
                cfg._ws_data_hash = "csmar:" + csmar_data_anchor()
                cfg._ws_data_root = str(CSMAR_DIR)
                cfg._ws_follow_data_directory_links = True
                cfg._ws_data_scope = "all recognized files under data_csmar"
                cfg._ws_protocol_name = "confirmation_cn_equity_csmar"
            else:
                cfg._ws_data_hash = mf.data_manifest_hash(CACHE_DIR)
                cfg._ws_data_root = str(CACHE_DIR)
                cfg._ws_data_scope = "all recognized files under cache data root"
                cfg._ws_protocol_name = "confirmation_cn_equity"
        result["data"] = data_info
        # O3: 名实校验 —— 因子名声称的池与实际数据池不符时当场警告(不阻塞)
        _uc = _check_universe_claim(args.name or args.factor_id,
                                    args.expression, data_info)
        if _uc:
            result["universe_warning"] = _uc
        result["fwd_timing"] = "next_open"
        result["holdout_start"] = holdout_start

        # 配置必须与注册协议逐项一致。任何协议升级都产生新版本和新指纹，
        # 不能靠命令行或脚本常量原地改写。
        _cth = evaluation_protocol["thresholds"]
        cfg.prescreen = PrescreenThresholds(
            min_abs_rankic=float(_cth["min_abs_rankic"]),
            min_icir=float(_cth["min_icir"]),
            min_coverage=float(_cth["min_coverage"]),
            max_turnover=3.0,
            turnover_n_top=int(evaluation_protocol["top_k"]["value"]),
        )
        cfg.dsr_pass = float(_cth["min_dsr_probability"])
        cfg.wf_icir_pass = float(_cth["min_walk_forward_icir"])
        cfg.worst_seg_z_pass = float(_cth["min_worst_segment_z"])
        cfg.pbo_max = float(_cth["max_pbo"])
        cfg.holdout_min_abs_ic = float(_cth["min_holdout_abs_ic"])
        cfg.winsorize = bool(evaluation_protocol["winsorization"]["enabled"])
        cfg.winsorize_lower = float(evaluation_protocol["winsorization"]["lower"])
        cfg.winsorize_upper = float(evaluation_protocol["winsorization"]["upper"])
        cfg.neutralize_amount = bool(evaluation_protocol["neutralization"]["enabled"])
        cfg.cost_model = bool(evaluation_protocol["cost_model"]["enabled"])
        _confirm_type = ("synthetic" if args.demo else str(cfg.universe_type))
        cfg.factor_evaluation_start = result["eval_window_start"]
        _attach_evaluation_protocol(cfg, panel, _confirm_type)

        require_complete_backtest_inputs(panel, fwd, hold=int(spec.label.horizon),
            expression=args.expression, universe_mask=universe_mask, factor=_confirm_scores)
        cfg.strict_backtest_data = True
        from certalpha.formula_confirmation_replay import make_formula_runner
        _full_runner = make_formula_runner(spec, cfg, _history, strict_evidence,
            corporate_actions=getattr(bundle, "corporate_actions", None),
            universe_mask=universe_mask)
        orch = Orchestrator(cfg)
        orch.live_feed = None
        _live(args.workdir, "全链检验(预筛→全检→holdout)", 20)
        # 参数族必须由编排器在 train_eval 分割、标签边界隔离后构建。
        # 不能在这里用完整 panel/fwd 预计算后再裁结果：那样已经读取封存标签。
        rec = orch.process(
            spec, _history, _history_labels, param_family_returns=None,
            universe_mask=universe_mask,
            statistical_campaign=(strict_evidence or {}).get("campaign"),
            full_pipeline_runner=_full_runner,
            corporate_actions=getattr(bundle, "corporate_actions", None))
        result["trial_id"] = rec.get("trial_id")
        st = rec.get("stages", {}) or {}
        pre = st.get("prescreen", {}) or {}
        fc = st.get("fullcheck", {}) or {}
        tail = st.get("tail_portfolio", {}) or {}
        port = st.get("portfolio_execution", {}) or {}
        result["legacy_diagnostics"] = {
            "tail_portfolio": tail, "platform_replica": st.get("platform_replica") or {}}
        result["portfolio_execution"] = port
        result["statistical_report"] = st.get("statistical_report", {})
        hold = st.get("holdout", {}) or {}
        metrics.update(
            rankic=pre.get("mean_rankic"), icir=pre.get("icir"),
            **{k: pre[k] for k in ("score_basis", "selection_sign", "direction_declared",
                                  "raw_rankic", "raw_icir") if k in pre},
            coverage=pre.get("coverage"),
            dsr=(fc.get("dsr", {}) or {}).get("probability"),
            dsr_sr_annualized=(fc.get("dsr", {}) or {}).get("sr_annualized"),
            dsr_note=(fc.get("dsr", {}) or {}).get("note"),
            pbo=(fc.get("pbo", {}) or {}).get("pbo"),
            wf_icir=(spec.oos.walk_forward_icir
                     if spec.oos.walk_forward_icir is not None
                     else (fc.get("walk_forward") or {}).get("wf_icir")),
            holdout_mean_ic=hold.get("mean_ic"),
            holdout_passed=hold.get("passed"),
            holdout_reason=hold.get("reason"),
            turnover=pre.get("turnover"),
            pool_admitted=(st.get("pool", {}) or {}).get("admitted"),
            # 区分度/实操性 (从预筛阶段透传)
            monotonicity=pre.get("monotonicity"),
            strict_monotonic=pre.get("strict_monotonic"),
            group_means=pre.get("group_means"),
            top_bottom_spread=pre.get("top_bottom_spread"),
            annual_turnover=pre.get("annual_turnover"),
            # 读数升级 #4/#5: 置换检验 p 值 + 信号半衰期 + 自相关衰减曲线
            monotonicity_pvalue=pre.get("monotonicity_pvalue"),
            signal_halflife_days=pre.get("signal_halflife_days"),
            autocorr_lags=pre.get("autocorr_lags"),
            # 读数升级 #2/#7: DSR 口径对照 + 试验预算消耗率
            trials_sr_std=(st.get("dsr_population") or {}).get("trials_sr_std"),
            trial_budget_ratio=(st.get("dsr_population") or {}).get("trial_budget_ratio"),
            # 读数升级 #8: 封存纪律压力读数
            frozen_out_of_set_share=(st.get("frozen_shortlist") or {}).get("out_of_set_share"),
        )
        status = rec.get("status")
        # 拒绝原因: 优先 record.reject_reason → spec.reject_reason(编排器写入) → error
        reason = (rec.get("reject_reason") or spec.reject_reason
                  or rec.get("error") or "")
        if not reason and status == "rejected":
            # 部分拒绝路径不写 reject_reason → 从 rejection_log 兜底取最后一条
            rj = Path(args.workdir) / "rejection_log.jsonl"
            if rj.exists():
                lines = [l for l in rj.read_text(encoding="utf-8").splitlines()
                         if l.strip()]
                if lines:
                    reason = str(json.loads(lines[-1]).get("detail", ""))
        if status == "passed":
            result.update(status="success", execution_state="succeeded",
                          evaluated=True,
                          reason="通过全部闸门入池(历史回测, 不代表未来收益)")
        elif status == "needs_revision":
            result.update(status="needs_revision", execution_state="succeeded",
                          evaluated=True,
                          reason="证据不足: " + str(reason)[:160])
        elif status == "rejected":
            result.update(status="rejected", execution_state="succeeded",
                          evaluated=True,
                          reason="已拒绝: " + str(reason)[:160])
        else:
            result.update(status="not_evaluated",
                          execution_state="infra_error",
                          error_class="WORKER_EXCEPTION",
                          evaluated=False,
                          reason="确认编排器未形成研究判定: " + str(reason or status)[:160])

        # 图表(与判定独立: 被拒因子同样出图供证据对照)
        _live(args.workdir, "历史描述性图表（非成交账本）", 85)
        try:
            series, chart = _chart_series(lambda _: _confirm_scores * selection_sign(spec.params),
                                          panel, fwd, args.workdir, hold=int(spec.label.horizon),
                                          universe_mask=universe_mask if cfg.use_universe_mask else None)
            result["series"] = series
            result["chart"] = chart
        except BacktestDataGapError:
            raise
        except Exception as e:  # noqa: BLE001
            result["chart_error"] = f"{type(e).__name__}: {e}"[:500]
            result["chart"] = {"status": "FAILED", "error": result["chart_error"]}

    # Both paths share the same return-source gate; old diagnostic figures stay nested.
    metrics.update(_execution_metrics(result.get("portfolio_execution") or {}))
    result["metrics"] = metrics
    result["fingerprints"] = _fingerprints(cfg)
    result["n_trials"] = (None if result.get("evaluation_only") else _trial_count())
    result["elapsed_s"] = round(time.perf_counter() - t0, 1)
    # 终态 live: 完整序列入 live.json(轮询方在 WS_RESULT 解析前即可出全图)
    if result.get("chart_error") or (result.get("chart") or {}).get("error"):
        _live(args.workdir, "历史诊断图失败（见错误详情）", 99)
    elif result.get("series"):
        _live(args.workdir, "图表序列完成", 99, partial=result["series"])
    else:
        _live(args.workdir, "完成(无图表序列)", 99)
    print("##WS_RESULT## " + json.dumps(result, ensure_ascii=False))


def _trial_count() -> int:
    from certalpha import trial_ledger as tl
    return tl.read_count()


def entrypoint():
    try:
        main()
        return 0
    except LedgerError as exc:
        result = dict(status="failed", execution_state="infra_error", evaluated=False,
                      error_class="TRIAL_LEDGER_ERROR", evidence_state="incomplete",
                      reason=f"试验台账证据不完整，未发布研究结论。{exc}")
        print("[TRIAL_LEDGER_ERROR] " + str(exc), file=sys.stderr, flush=True)
        print("##WS_RESULT## " + json.dumps(result, ensure_ascii=False), flush=True)
        return 4
    except BacktestDataGapError as exc:
        workdir = sys.argv[sys.argv.index("--workdir") + 1]
        result = write_data_gap_failure(exc, workdir)
        _live(workdir, "回测中断：数据缺口", 100)
        print("[BACKTEST_DATA_GAP] " + str(exc), file=sys.stderr, flush=True)
        print("##WS_RESULT## " + json.dumps(result, ensure_ascii=False), flush=True)
        return 3


if __name__ == "__main__":
    sys.exit(entrypoint())
