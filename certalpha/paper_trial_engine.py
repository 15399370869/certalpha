"""One evaluation-only simulation for an approved web chat plan.

The paper is provenance, not a certification of the proposed signal. This module
has no mining queue, optimization loop, model client or order submission path.
"""
from __future__ import annotations

from datetime import date
import gzip
from itertools import groupby
import json
import math
from pathlib import Path
import re
import sys
import traceback
from types import SimpleNamespace

from .chat_progress import public_text
from .chat_workflow import canonical_command, digest, file_hash
from .paper_trial import _quality_examples, _write

_ROOT = Path(__file__).resolve().parent.parent


def _parameters(request):
    from .direction_check import check_direction
    from .formula_validation import validate_formula
    from .holdout import MINING_END
    from .intent_probe import require_factor

    cmd, plan, authorization = request["command"], request["plan"], request["approval"]
    if (request["scope"] != "independent_history" or len(plan["steps"]) != 1
            or request["plan_hash"] != digest(plan) or authorization["plan_hash"] != digest(plan)
            or authorization["by"] != "local_user" or authorization["version"] != request["version"]
            or plan["steps"][0]["command"] != cmd or canonical_command(cmd) != cmd
            or cmd["action"] != "mine_factor" or cmd["mode"] != "prescreen"
            or cmd["universe"] != "hs300" or cmd["data_source"] != "csmar"
            or "trading_design" not in cmd or len(request["sources"]) != 1
            or not re.fullmatch(r"pdf:[0-9a-f]{64}", request["sources"][0]["paper_id"])):
        raise ValueError("试算计划、授权、原件或参数与冻结内容不符。")
    if date.fromisoformat(cmd["end_date"]) > date.fromisoformat(MINING_END):
        raise ValueError("此试算不可触及留出期。")
    fields = set(validate_formula(cmd["expression"])["fields"])
    if not fields or fields - {"open", "high", "low", "close", "volume", "amount"}:
        raise ValueError("此试算仅支持 CSMAR 日行情字段，未替换表达式。")
    probe = require_factor(cmd)
    direction = check_direction(cmd["expression"], hypothesis=cmd["hypothesis"],
                                expected_sign=cmd["direction"], family=cmd["family"])
    if direction["verdict"] == "conflict" and probe.get("direction") != "pass":
        raise ValueError("公式与假设方向冲突，未反转选股方向。")
    return cmd


def _load(cmd):
    # Keep the production reader and its rejection of unreviewed joint
    # distributions intact. This trial has a separate, reviewed event receipt.
    from .chat_index_scope import history_start
    from .index_pit_v1 import PREFIX12
    from .paper_trial_actions import load_actions
    from .pit_data import get_panel
    from .portfolio_execution import REQUIRED_FIELDS

    start, end = cmd["start_date"], cmd["end_date"]
    if history_start("hs300", start, end) != start:
        raise ValueError("可用的成分起点晚于申请区间，未缩短区间。")
    pit = get_panel(fields=sorted(REQUIRED_FIELDS | {"limit_status_known"}), universe=PREFIX12+"hs300",
                    start=start, end=end, asof_rule="after_close", adjustment="csmar_total_return",
                    availability_lag=0)
    panel, meta = pit.data, pit.metadata
    codes = list(panel["close"].columns)
    lo, hi = str(panel.index[0].date()), str(panel.index[-1].date())
    actions = load_actions(codes, lo, hi)
    coverage = meta["universe_coverage"]
    info = dict(source=meta["source"], stocks=len(codes), days=len(panel), start=lo, end=hi,
                universe="hs300", index_code=coverage["index_code"], universe_type=meta["universe_type"],
                pit_source="v1.2", snapshot_sha256=meta["source_manifest_anchor"],
                asof_rule=meta["query"]["asof_rule"], adjustment=meta["query"]["adjustment"],
                pit_contract_hash=meta["query"]["base_contract"], pit_query_hash=meta["query_hash"],
                historical_publication_verified=coverage["historical_publication_verified"],
                corporate_action_source=actions["metadata"]["source"], corporate_action_rows=len(actions["rows"]),
                corporate_action_data_anchor=actions["metadata"]["data_anchor"],
                reconciliation=actions["metadata"].get("reconciliation"))
    return SimpleNamespace(corporate_actions=actions["rows"], action_meta=actions["metadata"]), panel, info


def _members(cmd, bundle, panel, info):
    from .factor_window import align_members
    from .index_pit_v1 import PIN12, POOLS

    expected = dict(universe="hs300", index_code=POOLS["hs300"][0], universe_type="point_in_time",
                    pit_source="v1.2", snapshot_sha256=PIN12, asof_rule="after_close",
                    adjustment="csmar_total_return")
    coverage = panel.attrs.get("universe_coverage") or {}
    if (any(info.get(k) != v for k, v in expected.items()) or not info["source"].startswith("CSMAR")
            or coverage.get("membership_complete") is not True or coverage.get("index_code") != "000300"
            or coverage.get("snapshot_sha256") != PIN12 or bundle.corporate_actions is None):
        raise ValueError("缺少指定版本的沪深300逐日成分、CSMAR 行情或公司行动。")
    if (panel.empty or panel.index.has_duplicates or not panel.index.is_monotonic_increasing
            or panel.columns.has_duplicates or len(panel) != info["days"]
            or not cmd["start_date"] <= info["start"] <= info["end"] <= cmd["end_date"]
            or info["start"] != str(panel.index[0])[:10] or info["end"] != str(panel.index[-1])[:10]):
        raise ValueError("交易日与批准区间或行情元数据不一致。")
    mask = align_members(panel["universe_member"], panel.index, panel["close"].columns)
    daily = coverage["daily"]
    if len(daily) != len(mask):
        raise ValueError("沪深300成分证据未覆盖完整行情。")
    for (day, count), row in zip(mask.sum(axis=1).items(), daily):
        if (str(day)[:10] != row["date"] or count <= 0 or count != row["expected_members"]
                or not row["membership_complete"] or row["missing_panel_codes"]):
            raise ValueError(f"沪深300成分未完整对齐，日期 {str(day)[:10]}。")
    return mask


def _code_hash():
    modules = ("paper_trial_engine", "paper_trial", "index_pit_v1", "pit_data", "factor_window",
               "orchestrator", "formula_validation", "lookahead", "prescreen", "trading_design",
               "panel_loader", "portfolio_execution", "portfolio_evaluation", "trade_journal",
               "backtest_data_guard", "evaluation_protocol", "paper_data_gate")
    modules += ("paper_trial_actions", "corporate_action_quality", "execution_core", "execution_data_quality",
                "execution_schema", "pipeline", "execution_rates", "action_supplements")
    paths = [f"certalpha/{m}.py" for m in modules]
    return digest({p: file_hash(_ROOT / p) for p in paths})


def _values_for_signal(panel):
    # pandas copies attrs for each column during hashing. Daily membership
    # evidence is checked once in _members and retained on the execution panel.
    view = panel.copy(deep=False)
    view.attrs = {}
    return view


def _signal(cmd, panel, mask):
    from .factor_window import selection_sign, signal_window, with_membership
    from .lookahead import detect_lookahead
    from .orchestrator import compile_expression

    source = with_membership(panel, mask)
    formula = compile_expression(SimpleNamespace(expression=cmd["expression"]), source)
    values = formula(source)
    if detect_lookahead(formula, source, f_full_precomputed=values)["lookahead"]:
        raise ValueError("因子未通过截断重算，停止试算。")
    scores, window = signal_window(values, source, mask)
    if not window["valid_rows"] or len(scores) <= cmd["trading_design"]["label_horizon_days"]:
        raise ValueError("可评价信号不足。")
    return scores * selection_sign(cmd), window


def _years(journal, benchmark, metrics):
    rows = []
    previous = journal["initial_cash_cents"]
    if benchmark:
        if [x["date"] for x in benchmark["returns"]] != [d["date"] for d in journal["daily"]]:
            raise ValueError("基准与资金日期未对齐。")
        index = {x["date"]: x["return"] for x in benchmark["returns"]}
    for year, group in groupby(journal["daily"], lambda row: row["date"][:4]):
        days = list(group)
        last = days[-1]["equity_cents"]
        net = last / previous - 1
        previous = last
        ref = math.prod(1 + index[d["date"]] for d in days) - 1 if benchmark else None
        rows.append(dict(year=year, net=net, index=ref,
                         difference=100 * (net - ref) if ref is not None else None))
    for name, key in (("net", "net"), ("index", "benchmark")):
        if metrics[key] is not None and not math.isclose(
                math.prod(1 + row[name] for row in rows) - 1, metrics[key], abs_tol=1e-10):
            raise ValueError("年度复合收益与完整账本不符。")
    return rows


def _portfolio(cmd, scores, live, actions, info, gaps):
    from .backtest_data_guard import require_execution_evidence
    from .portfolio_execution import safe_portfolio_execution
    from .portfolio_evaluation import evaluate_portfolio, index_inputs

    design = cmd["trading_design"]
    port = safe_portfolio_execution(scores, live, corporate_actions=actions, exploratory_history=True,
                                    trading_design=design, protocol_ref=design["cost_assumption_ref"])
    require_execution_evidence(port)
    journal = port["trade_journal"]
    # Never report a prefix or compare to a shorter benchmark.
    dates = [str(d)[:10] for d in live.index]
    if (not journal.get("complete") or [journal["initial_date"], *journal["dates"]] != dates
            or [r["date"] for r in journal["daily"]] != dates[1:]
            or port["protocol_ref"] != design["cost_assumption_ref"]):
        raise ValueError("交易账本未覆盖全部信号日期，或费用协议不符。")
    inputs = index_inputs(info, port)
    benchmark = inputs.get("benchmark")
    if not benchmark:
        gaps.append(inputs.get("benchmark_gap") or "沪深300指数无法逐日对齐，未计算基准和超额收益。")
    evaluation = evaluate_portfolio(port, benchmark=benchmark)
    if evaluation["status"] != "computed":
        raise ValueError(evaluation.get("reason") or "完整账本校验失败。")
    groups, summary = evaluation["groups"], port["summary"]
    def value(category, key):
        return groups[category][key]["value"]
    metrics = dict(
        base=journal["initial_date"], end=journal["dates"][-1], capital=journal["initial_cash_cents"]/100,
        net=value("returns", "cumulative_return"), benchmark=value("returns", "benchmark_return"),
        excess=value("returns", "excess_return"), annualized=value("returns", "annualized_return"),
        volatility=value("risk", "annualized_volatility"), drawdown=value("risk", "max_drawdown"),
        sharpe=value("risk_adjusted", "sharpe"), turnover=value("trading", "annualized_turnover"),
        gross=summary["gross_return"], fills=port["portfolio"]["actual_fill_count"],
        blocked_buys=summary["blocked_buy_count"], blocked_sells=summary["blocked_sell_count"],
        costs={k: summary[k] for k in ("commission", "stamp_tax", "spread_cost", "slippage_cost", "impact_cost")})
    if not math.isclose(metrics["net"], summary["net_return"], abs_tol=1e-10):
        raise ValueError("重新对账的净收益与执行层不一致。")
    years = _years(journal, benchmark, metrics)
    if not metrics["fills"]:
        gaps.append("没有实际模拟成交，仅反映未投资现金，不能评价持股收益。")
    execution = port["execution"]
    if (execution["top_n"] != design["selection"]["top_n"]
            or execution["rebalance_days"] != design["rebalance_days"]
            or execution["entry_time"] != "t+1_open"):
        raise ValueError("选股数量、再平衡间隔或成交时点与批准计划不符。")
    if estimates := execution.get("research_fractional_events"):
        gaps.append(f"{len(estimates)} 次送转缺少账户零碎股处置凭证，沿用历史试算的整股向下取整情景，"
                    f"不计尾数补款。首例为 {estimates[0]['date']} 的 {estimates[0]['instrument']}。")
    if checks := execution.get("research_amount_checks"):
        gaps.append(f"{len(checks)} 个股票日的均价与收盘价偏离超过 20%，成交均价在日内高低价之间，保留原成交额。")
    if stale := port.get("execution_evidence", {}).get("stale_signal_valuations"):
        gaps.append(f"{len(stale)} 次持仓用最近可见收盘价估值，该价格未用作成交价。")
    problems = port.get("execution_data_quality", {}).get("problems", [])
    if problems:
        gaps.append("执行数据质量提示（保留原始标记）：" + "、".join(
            f"{p['reason']} {p['count']} 条" for p in problems))
    gaps.append("日线模拟无法核实开盘实际成交，交易限制、价差和冲击按冻结协议处理。")
    if benchmark:
        gaps.append("组合计入公司行动，基准为沪深300价格指数，差值包含分红口径影响。")
    return metrics, years, port, inputs


def _diagnostics(cmd, panel, mask, scores, binding):
    """Full-coverage forward labels are only for diagnostics, never for selecting trades."""
    from .backtest_data_guard import require_complete_backtest_inputs
    from .evaluation_protocol import prescreen_thresholds_from_binding
    from .panel_loader import build_fwd_returns
    from .prescreen import prescreen_with_ic

    h = cmd["trading_design"]["label_horizon_days"]
    fwd = build_fwd_returns(panel["close"], h, open_=panel["open"], timing="next_open")
    live, future, members = panel.loc[scores.index], fwd.loc[scores.index], mask.loc[scores.index]
    missing, layers = {}, []
    # This is the explicit observation-counting mode for research. The
    # execution book above never receives labels or the available-pair mask.
    require_complete_backtest_inputs(live, future, hold=h, expression=cmd["expression"],
                                     universe_mask=members, missing_counts=missing)
    import numpy as np
    mature = members.iloc[:-h]
    usable = mature & np.isfinite(scores.iloc[:-h])
    missing["signal"] = int((mature & ~usable).to_numpy().sum())
    complete_pairs = int((usable & np.isfinite(future.iloc[:-h])).to_numpy().sum())
    pr, calendar = prescreen_with_ic(lambda _: scores, live, future,
                                    thresholds=prescreen_thresholds_from_binding(binding), universe_mask=members,
                                    exploration_layers=layers)
    if not pr.icir_valid:
        raise ValueError("完整有效的逐日截面不足，未采用默认占位值。")
    group_days = sum(1 for day in layers if all(x is not None for x in day["returns"]))
    return dict(rankic=pr.mean_rankic, icir=pr.icir if calendar.std() > 1e-12 else None, missing=missing,
                coverage=pr.coverage, days=int(calendar.count()), groups=pr.group_means, group_days=group_days,
                pairs=complete_pairs, total=int(mature.to_numpy().sum()))


def _json_value(value):
    if isinstance(value, date):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(type(value).__name__)


def run(request, folder):
    from .backtest_data_guard import BacktestDataGapError
    from .evaluation_protocol import CHAT_HISTORY_REF, bind_protocol
    from .paper_data_gate import check_paper_data, panel_fingerprint

    cmd = _parameters(request)
    source = request["sources"][0]
    code_hash = _code_hash()
    bundle, panel, info = _load(cmd)
    mask = _members(cmd, bundle, panel, info)
    (folder / "data.ok").touch(exist_ok=False)
    values = _values_for_signal(panel)
    data_hash = panel_fingerprint(values)
    gate = check_paper_data(dict(cmd, paper_data_required=True, paper_sources=[source["paper_id"]]), panel=panel)
    gaps = ["只检验网页提出的代理表达式，未复现原论文模型。未执行正式预筛、入池或独立样本外确证。"]
    if not gate["allowed"]:
        gaps.append("论文预筛仍受限。" + public_text(gate["reason"], 185))
    if not source["published"] or source["published"][:10] > info["start"]:
        gaps.append("论文在样本开始时尚无可用证据，结果仅为事后描述。")
    if not info["historical_publication_verified"]:
        gaps.append("使用逐日重建的历史成分，未核验各次调整公告的实际发布时间。")
    scores, window = _signal(cmd, values, mask)
    binding = bind_protocol(CHAT_HISTORY_REF, universe_id="hs300", universe_type=info["universe_type"],
                            data_source="csmar", date_start=info["start"], date_end=info["end"],
                            code_hash=code_hash, data_hash=data_hash)
    # Fund the account and the matched benchmark on the first requested session.
    # Keep the rebalance grid fixed. Warmup scores stay missing (cash only).
    funded = scores.reindex(panel.index)
    (folder / "signal.ok").touch(exist_ok=False)
    metrics, years, port, inputs = _portfolio(cmd, funded, panel, bundle.corporate_actions, info, gaps)
    if any(t["date"] <= window["evaluation_start"] for t in port["trade_journal"]["trades"]):
        raise ValueError("出现早于首个可用信号次日的成交。")
    (folder / "ledger.ok").touch(exist_ok=False)
    signal = observed = None
    try:
        diagnostic = _diagnostics(cmd, panel, mask, scores, binding)
        diagnostic = json.loads(json.dumps(diagnostic, allow_nan=False, default=_json_value))
        if any(diagnostic["missing"].values()):
            observed = diagnostic
            missing = observed["missing"]
            gaps.append(f"信号与到期标签未全覆盖。按池内股票日计，缺信号 {missing['signal']:,} 个，"
                        f"缺到期收益 {missing['forward_return']:,} 个，两类可能重叠。仅在诊断时按可用配对统计，"
                        "未填补缺口，未根据未来标签改变持仓。")
        else:
            signal = diagnostic
    except BacktestDataGapError as exc:
        d = exc.details
        gaps.append(f"未报告全截面 RankIC 和分组收益。{d['date'] or ''} {d['field'] or ''} "
                    f"{'、'.join(d['codes'][:4])} {d['reason']}。未填补缺失标签或按未来收益筛选持仓。")
    except (ValueError, ArithmeticError, TypeError) as exc:
        traceback.print_exc()
        gaps.append("未报告信号诊断。" + public_text(str(exc), 150))
    if code_hash != _code_hash():
        raise ValueError("试算期间执行代码发生变化，未发布结果。")
    evidence = dict(schema="independent-history/v1", request_sha256=digest(request),
                    evaluation_only=True, eligible_for_candidate_selection=False,
                    action_metadata=getattr(bundle, "action_meta", {}), actions=bundle.corporate_actions,
                    binding=binding, gate=gate, data=info, inputs=inputs,
                    journal=port["trade_journal"], summary=port["summary"], execution=port["execution"],
                    protocol_hash=port["protocol_hash"], factor_hash=port["factor_hash"],
                    execution_evidence=port["execution_evidence"],
                    execution_data_quality=port["execution_data_quality"])
    path = folder / "journal.json.gz"
    with gzip.open(path, "xt", compresslevel=3, encoding="utf8") as stream:
        json.dump(evidence, stream, default=_json_value, ensure_ascii=False, allow_nan=False)
    report = dict(status="computed", evaluation_only=True, research_scope=CHAT_HISTORY_REF,
                  data=dict(info, signal_window=window), metrics=metrics, years=years,
                  signal=signal, observed_signal=observed, gaps=gaps,
                  quality_examples=_quality_examples(port["execution_data_quality"]["problems"]),
                  panel_sha256=data_hash, code_sha256=code_hash, journal_sha256=file_hash(path))
    return json.loads(json.dumps(report, default=_json_value, ensure_ascii=False, allow_nan=False))


def main(folder):
    claim = json.loads((folder / "request.json").read_bytes())
    request = claim["request"]
    if digest(request) != claim["request_sha256"]:
        raise ValueError("独立试算请求指纹不符。")
    try:
        report = run(request, folder)
    except Exception as exc:
        # No partial P&L on an interrupted or corrupt ledger. Keep the traceback
        # in this task's private log and only a sanitised reason in the chat.
        traceback.print_exc()
        reason = public_text(str(exc), 220)
        if isinstance(exc, OSError) or re.search(r"[A-Za-z]:[\\/]", reason):
            reason = "无法读取需要的本地文件或保存账本。"
        report = dict(status="not_evaluated", reason=f"{type(exc).__name__}　{reason}")
    _write(folder / "worker.json", dict(request_sha256=claim["request_sha256"], report=report))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
