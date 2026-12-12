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

WS_PROTOCOL_VERSION = "v2.4"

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
    icirs = [e.get("icir") for e in all_prior
             if e.get("event_type") == "icir_observed" and e.get("icir") is not None]
    return {
        "ast_hash": _ast_hash(expression),
        "n_prior_trials": len(entries),
        "last_icir": icirs[0] if icirs else None,
    }


def _record_prescreen_trial(spec, protocol_hash: str, ast_hash: str) -> None:
    """工作台预筛 = 一次真实假设尝试, 计入全局 trial ledger(失败同等入档)。

    修复: 此前工作台预筛只算指标不写 ledger, 导致 n_trials 与真实探索量脱节,
    DSR 多重检验修正被低估。此处与 Orchestrator.process 的 process_entry 对齐。
    """
    from certalpha import trial_ledger as tl
    try:
        tl.increment(
            label=spec.factor_id,
            event_type="process_entry",
            factor_id=spec.factor_id,
            family_id=spec.params.get("family", ""),
            seed=42,
            protocol_hash=protocol_hash,
            campaign_id="ws_play",   # O3: 工作台探索专属 campaign, 与正式 d3 链隔离
            ast_hash=ast_hash,
            trial_kind="exploration",
            selection_reason="workspace_prescreen")
    except Exception:  # noqa: BLE001
        pass


def _record_prescreen_observation(spec, icir: float, protocol_hash: str,
                                  ast_hash: str) -> None:
    """预筛通过的 ICIR 观测写入全局 ledger, 供 DSR 横截面估计(不计新 trial)。"""
    from certalpha import trial_ledger as tl
    try:
        tl.append_observation(spec.factor_id, icir,
                              family_id=spec.params.get("family", ""),
                              seed=42, protocol_hash=protocol_hash,
                              ast_hash=ast_hash)
    except Exception:  # noqa: BLE001
        pass


def _append_pending(workdir: str, entry: dict) -> None:
    """预筛通过 → 追加待确认队列(按 ast_hash 去重)。

    §6.5 并发安全: 本追加(子进程)与服务端 _confirm_pending 整表重写
    (父进程)跨进程并发, 读-去重-写整段持文件锁, 防丢更新。
    """
    from certalpha.task_control import file_lock
    p = _pending_file(workdir)
    p.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(p, timeout=10.0):
        existing: set[str] = set()
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        existing.add(json.loads(line).get("ast_hash", ""))
                    except json.JSONDecodeError:
                        continue
        if entry.get("ast_hash") in existing:
            return
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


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

def _chart_series(factor_fn, panel, fwd, workdir: str,
                  top_n: int = 10, hold: int = 5, cost: float = 0.00155,
                  chunk: int = 40, universe_mask=None, expression: str = "") -> tuple[dict, dict]:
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
    for j, d in enumerate(dates[:-hold]):
        f_day = factor.iloc[j]
        r_day = fwd.iloc[j]
        ok = np.isfinite(f_day) & np.isfinite(r_day)
        if ok.sum() >= 10 and f_day[ok].nunique() > 1 and r_day[ok].nunique() > 1:
            ic = float(f_day[ok].rank().corr(r_day[ok].rank()))
            if ic == ic:
                ics.append(ic)
        if j % 120 == 0:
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
      * PIT 成分快照 ≥2 期(逐期成分切换真实生效)
      * 退市存活 mask 已并入面板(G4: T≥退市日逐日剔除必须生效)
    """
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
                end_date: str = "", universe: str = "hs300", expression: str | None = None):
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
        _universe = (universe if universe in ("hs300", "a500", "zz1000", "all")
                     else "zz1000")
        # 因子计算字段之外同时挂载组合执行所需的 PIT 状态。组合层不得再从
        # open/close 猜停牌、退市、一字板或复权口径。
        _execution_fields = {
            "adjustment_factor", "universe_member", "is_listed", "is_delisted",
            "listing_date", "is_suspended", "is_st", "has_market_row",
            "is_one_price_limit_up", "is_one_price_limit_down", "limit_status_known",
        }
        _available = set(DATA_SOURCE_FIELDS["csmar"])
        if expression is not None:
            import ast
            names = {n.id for n in ast.walk(ast.parse(expression, mode="eval")) if isinstance(n, ast.Name)}
            _available &= names | {"close","open","high","low","volume","amount"}
        _fields = sorted(_available | _execution_fields)
        pit = get_panel(
            fields=_fields, universe=_universe,
            start=start_date or "20150101", end=end_date or pd.Timestamp.today().date(),
            asof_rule="after_close", adjustment="csmar_total_return",
            availability_lag=0)
        bundle, panel = pit.bundle, pit.data
        bundle.panel = panel
        bundle.close = pit.field("close")
        bundle.open_ = pit.field("open")
        bundle.high = pit.field("high")
        bundle.low = pit.field("low")
        bundle.volume = pit.field("volume")
        bundle.amount = pit.field("amount")
        from certalpha.pit_data import get_corporate_actions
        _actions = get_corporate_actions(
            codes=bundle.codes,
            start=str(panel.index.min().date()), end=str(panel.index.max().date()))
        bundle.corporate_actions = _actions["rows"]
        bundle.meta["corporate_actions"] = _actions["metadata"]
        info = {
            "stocks": len(bundle.codes), "days": len(panel.index),
            "start": str(panel.index.min().date()), "end": str(panel.index.max().date()),
            "source": pit.metadata["source"], "universe": _universe,
            "pit_query_hash": pit.metadata["query_hash"],
            "pit_contract_hash": pit.metadata["contract_hash"],
            "asof_rule": "after_close", "adjustment": "csmar_total_return",
            "universe_type": pit.metadata["universe_type"],
        }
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
                    choices=["zz1000", "hs300", "a500", "all"],
                    help="csmar 数据源的指数成分: zz1000(默认)|hs300|a500|all")
    ap.add_argument("--start-date", default="")
    ap.add_argument("--end-date", default="")
    ap.add_argument("--confirm-profile", default="",
                    choices=["", "confirmation_pit_strict",
                             "confirmation_snapshot_padded"],
                    help="仅独立确证 worker 可传；必须与冻结合同一致")
    ap.add_argument("--prescreen-options-json", default="")
    ap.add_argument("--confirmation-job", default="")
    ap.add_argument("--paper-context-json", default="{}")
    args = ap.parse_args()
    from certalpha._paths import ORIGIN_DIR
    from certalpha.experiment_snapshot import current_experiment
    binding_dir = Path(args.workdir)
    if args.mode == "confirm" and args.confirmation_job:
        binding_dir = Path(args.confirmation_job).parent
    experiment = current_experiment(binding_dir)
    from certalpha.paper_data_gate import check_paper_data
    try:
        paper_context = json.loads(args.paper_context_json)
        if not isinstance(paper_context, dict):
            raise ValueError("论文上下文须为对象")
        paper_entry = {**paper_context, "expression": args.expression,
            "data_source": args.data_source, "universe": args.universe,
            "start_date": args.start_date, "end_date": args.end_date}
        paper_check = (check_paper_data(paper_entry, demo=args.demo)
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
    if args.mode == "confirm" and (experiment is None or os.environ.get("CERTALPHA_CONFIRM_WORKER") != "1"):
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

    if __name__ == "__main__" and experiment is None and args.mode == "prescreen":
        from certalpha.experiment_snapshot import launch_direct
        argv = sys.argv[1:]
        # argparse keeps the last occurrence, including the --workdir= form.
        argv += ["--workdir", str(binding_dir.resolve())]
        raise SystemExit(launch_direct(__file__, binding_dir, argv))

    strict_evidence = None
    frozen_contract = None
    if args.mode == "confirm":
        from certalpha.confirmation_runtime import load_and_verify_job
        from certalpha.confirmation_evidence import load_confirmation_evidence
        if not args.confirmation_job:
            raise ValueError("缺已核验冻结任务，禁止仅凭环境变量进入确证")
        _job, _ctx = load_and_verify_job(
            args.confirmation_job, repo_root=Path(ORIGIN_DIR),
            code_root=Path(__file__).resolve().parents[1])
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
        strict_evidence = load_confirmation_evidence(frozen_contract, Path(ORIGIN_DIR))

    t0 = time.perf_counter()
    _live(args.workdir, "启动: 装载行情数据(快照较大时约10秒)", 5)
    from certalpha.spec import FactorSpec, LabelSpec
    from certalpha.evaluation_protocol import (
        assert_protocol_binding, bind_protocol, default_protocol_ref,
        get_protocol,
    )
    if args.mode == "prescreen":
        evaluation_protocol_ref = default_protocol_ref("prescreen")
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

    def _clip_factor_window(panel, fwd, fn):
        """数据可用性裁剪: 因子定义窗口晚于面板起点时(如估值数据 2018 起),
        把评估窗裁到因子首个有效日 — coverage 闸门不应惩罚数据边界。
        有效日 = 因子非NaN截面占比 >= 50%。无裁剪需求时原样返回。"""
        try:
            f = fn(panel)
            ratio = f.notna().mean(axis=1)
            valid = ratio.index[ratio >= 0.5]
            if len(valid) == 0:
                return panel, fwd, None
            w0 = valid[0]
            if w0 > panel.index[0]:
                panel = panel.loc[panel.index >= w0]
                fwd = fwd.loc[fwd.index >= w0]
                return panel, fwd, str(pd.Timestamp(w0).date())
        except Exception:  # noqa: BLE001 — 因子计算失败交给主链报错
            pass
        return panel, fwd, None

    metrics: dict = {}
    bundle = None  # synthetic runs have no corporate-action evidence
    result: dict = {"factor_id": args.factor_id, "name": args.name,
                    "expression": args.expression, "mode": args.mode,
                    "demo": bool(args.demo)}

    def _attach_evaluation_protocol(cfg, panel_, universe_type: str) -> dict:
        """生成不可静默覆盖的运行绑定，并把权威协议指纹装入编排配置。"""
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
    evaluation_only = (args.demo or
                       (args.data_source == "csmar" and args.universe == "a500"))
    if evaluation_only:
        if args.demo:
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
        from certalpha.prescreen import (PrescreenThresholds, prescreen,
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
                end_date=query_end, universe=args.universe,expression=args.expression)
            # 时间轴切割(2026-09-08): 挖掘段预筛同样吃按日 PIT mask ——
            # 评估截面 = 当日真实成分(幸存名单按纳入日期逐期生效),
            # 杜绝"用今天才知道的成分挖历史信号"。
            _ps_mask, _ps_mask_info = _resolve_universe_mask(bundle)
            if args.data_source=="csmar":
                # The PIT API supplies daily membership even in a window with zero changes.
                _ps_mask=panel["universe_member"].astype(bool)
                _ps_mask_info={"enabled":True,"reason":"PIT panel universe_member","universe_type":data_info["universe_type"]}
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
                cfg._ws_protocol_name = "workspace_prescreen_csmar"
            else:
                cfg._ws_data_hash = mf.data_manifest_hash(CACHE_DIR)
                cfg._ws_data_root = str(CACHE_DIR)
                cfg._ws_data_scope = "all recognized files under cache data root"
                cfg._ws_protocol_name = "workspace_prescreen"
            fwd_timing = "next_open"
        panel, fwd = _clip(panel, fwd)
        # 时间轴切割(2026-09-08 用户令, 硬性): 挖掘段截断至 2023-08-31 ——
        # 预筛/评估在物理上看不见 2023-09 之后任何数据, 消除"边挖边看尾巴"。
        # A500 是显式 evaluation_only 例外：仅做发布后描述性回测，且下方不记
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
                data_info["research_role"] = "post_launch_descriptive_backtest"
                data_info["eligible_for_candidate_selection"] = False
        except Exception as e:  # noqa: BLE001 — 截断失败必须报警而非静默放行
            result["mining_truncate_error"] = f"{type(e).__name__}:{str(e)[:120]}"
        if not evaluation_only and len(panel):
            # Rebuild *after* clipping so the final h labels cannot reach sealed prices.
            if str(panel.index.max())[:10] > MINING_END:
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
        paper_check = check_paper_data(paper_entry, panel=panel, demo=args.demo)
        result["paper_data_check"] = paper_check
        if not paper_check["allowed"]:
            result.update(status="not_evaluated", execution_state="paper_data_unavailable",
                          evaluated=False, reason=paper_check["reason"], metrics={})
            print("##WS_RESULT## " + json.dumps(result, ensure_ascii=False))
            return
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
                  "post_launch_descriptive" if evaluation_only else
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
        require_complete_backtest_inputs(panel, fwd, hold=int(spec.label.horizon),
            expression=args.expression, universe_mask=_ps_mask)
        panel, fwd, _w0 = _clip_factor_window(panel, fwd, factor_fn)
        if _w0:
            result["eval_window_start"] = _w0
            metrics["eval_window_start"] = _w0
            # Bind the actual clipped evaluation window, not the wider input.
            _binding = _attach_evaluation_protocol(cfg, panel, _ptype)
            cfg.prescreen = prescreen_thresholds_from_binding(_binding)
            phash = protocol_hash(cfg)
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
            _same_index = bool(getattr(_probe, "index", None) is not None
                               and _probe.index.equals(panel.index))
            _valid_rows = (int((_probe.notna().mean(axis=1) >= 0.5).sum())
                           if _same_index and hasattr(_probe, "notna") else 0)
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
            _checked_chart = _chart_series(lambda p: _probe, panel, fwd, args.workdir,
                hold=int(spec.label.horizon), universe_mask=_ps_mask, expression=args.expression)
            from certalpha.portfolio_execution import safe_portfolio_execution
            _scores = _probe * (-1 if spec.params.get("direction") == -1 else 1)
            result["portfolio_execution"] = safe_portfolio_execution(
                _scores, panel, corporate_actions=getattr(locals().get("bundle"), "corporate_actions", None),
                trading_design=spec.params.get('trading_design'))
            require_execution_evidence(result["portfolio_execution"])
            # 只有编译、数据可用性、前视检查全部通过后，才形成真实评价试验。
            # 工程错误/静态失败不会进入 DSR 分母或智能搜索训练样本。
            if not evaluation_only:
                _record_prescreen_trial(spec, phash, ast_hash)
            # 修复: 统一文档契约阈值(0.02/0.3/0.8), 不再对真实数据放松到 0.01/0.05
            th = cfg.prescreen
            _live(args.workdir, "预筛计算(RankIC/ICIR/覆盖度)", 25)
            pr = prescreen(factor_fn, panel, fwd, thresholds=th,
                           universe_mask=_ps_mask)
            if not evaluation_only and pr.icir_valid:
                from certalpha.branch_memory import feedback_record, scope_key
                result['research_memory'] = feedback_record(pr,panel.index,_label_horizon,
                    scope_key(args.data_source,data_info['universe'],selection))
                if result["research_memory"] and not args.demo:
                    from certalpha.paired_evidence import save_panel
                    result["research_memory"]["sample"] = save_panel(args.workdir,_probe,fwd,_ps_mask)
            result["evaluation_state"] = prescreen_evidence_state(pr)
            result["universe_mask"] = _ps_mask_info
            # Both accepted and rejected evaluable candidates retain the same evidence.
            from certalpha.portfolio_execution import safe_portfolio_execution
            from certalpha.statistical_validation import InferencePolicy, statistical_report
            from certalpha.prescreen import daily_rank_ic
            result["statistical_report"] = statistical_report(
                daily_rank_ic(_probe if _ps_mask is None else _probe.where(_ps_mask.reindex_like(_probe).fillna(False)), fwd).reindex(panel.index),
                direction=spec.params.get("direction"),
                policy=InferencePolicy(horizon=int(spec.label.horizon)),
                journal=result["portfolio_execution"].get("trade_journal"))
            if not evaluation_only:
                _record_prescreen_observation(spec, pr.icir, phash, ast_hash)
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
                           monotonicity=pr.monotonicity if pr.monotonicity else None,
                           strict_monotonic=bool(pr.strict_monotonic),
                           group_means=pr.group_means or None,
                           top_bottom_spread=pr.top_bottom_spread if pr.top_bottom_spread else None,
                           annual_turnover=pr.annual_turnover if pr.annual_turnover else None,
                           # 读数升级 #4/#5: 单调性置换检验 p 值 + 信号半衰期 + 自相关曲线
                           monotonicity_pvalue=getattr(pr, "monotonicity_pvalue", None),
                           signal_halflife_days=getattr(pr, "signal_halflife_days", None),
                           autocorr_lags=getattr(pr, "autocorr_lags", None) or None)
            # 旧描述性诊断，不能作为正式收益或与外部平台直接可比的证据。
            try:
                from certalpha.orchestrator import platform_style_metrics
                # F2 开关: CERTALPHA_NO_IMPACT=1 → impact_k=0 (关冲击成本,
                # 用于对照组拆解冲击成本效应 vs 幸存者池效应)
                _psm = platform_style_metrics(
                    factor_fn(panel), panel,
                    impact_k=0.0 if os.environ.get("CERTALPHA_NO_IMPACT") else 0.5,
                    universe_mask=_ps_mask)
                if _psm:
                    result["platform_replica"] = _psm
            except Exception:  # noqa: BLE001 — 读数失败不阻塞预筛
                pass
            if evaluation_only:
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
            elif pr.passed:
                # 预筛通过: 写入 DSR 横截面观测 + 待确认队列(闭环不再断链)
                _append_pending(args.workdir, {
                    "factor_id": args.factor_id, "name": args.name,
                    "expression": args.expression, "family": args.family,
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
            _live(args.workdir, "历史描述性图表（非成交账本）", 20)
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
                end_date=args.end_date, universe=args.universe)
            from certalpha.panel_loader import build_fwd_returns
            close = bundle.close[bundle.codes]
            fwd = build_fwd_returns(close, _label_horizon, open_=bundle.open_[bundle.codes],
                                    timing="next_open")
            universe_mask = None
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
            panel, fwd, _w0c = _clip_factor_window(panel, fwd, _fn_probe)
            if _w0c:
                result["eval_window_start"] = _w0c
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
        _attach_evaluation_protocol(cfg, panel, _confirm_type)

        require_complete_backtest_inputs(panel, fwd, hold=int(spec.label.horizon),
            expression=args.expression, universe_mask=universe_mask, factor=_fn_probe(panel))
        cfg.strict_backtest_data = True
        from certalpha.formula_confirmation_replay import make_formula_runner
        _full_runner = make_formula_runner(spec, cfg, panel, strict_evidence,
            corporate_actions=getattr(bundle, "corporate_actions", None),
            universe_mask=universe_mask)
        orch = Orchestrator(cfg)
        orch.live_feed = None
        _live(args.workdir, "全链检验(预筛→全检→holdout)", 20)
        # 参数族必须由编排器在 train_eval 分割、标签边界隔离后构建。
        # 不能在这里用完整 panel/fwd 预计算后再裁结果：那样已经读取封存标签。
        rec = orch.process(
            spec, panel, fwd, param_family_returns=None,
            universe_mask=universe_mask,
            statistical_campaign=(strict_evidence or {}).get("campaign"),
            full_pipeline_runner=_full_runner,
            corporate_actions=getattr(bundle, "corporate_actions", None))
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
            factor_fn = compile_expression(spec, panel)
            series, chart = _chart_series(factor_fn, panel, fwd, args.workdir, hold=int(spec.label.horizon),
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


def _trial_count() -> int | None:
    try:
        from certalpha import trial_ledger as tl
        return int(tl.read_count())
    except Exception:  # noqa: BLE001
        return None


def entrypoint():
    try:
        main()
        return 0
    except BacktestDataGapError as exc:
        workdir = sys.argv[sys.argv.index("--workdir") + 1]
        result = write_data_gap_failure(exc, workdir)
        _live(workdir, "回测中断：数据缺口", 100)
        print("[BACKTEST_DATA_GAP] " + str(exc), file=sys.stderr, flush=True)
        print("##WS_RESULT## " + json.dumps(result, ensure_ascii=False), flush=True)
        return 3


if __name__ == "__main__":
    sys.exit(entrypoint())
