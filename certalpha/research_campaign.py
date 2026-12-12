"""Cross-session exploration accounting. Counts are distinct from confirmed evidence."""
from collections import Counter
import math
import time
from .evaluation_protocol import content_hash
from .pool_state_card import formula_keys


def execution_scope(factor):
    """Match the worker's actual data source and pool before computing identity."""
    source = str(factor.get("data_source") or "static").strip().lower()
    pool = str(factor.get("universe") or "").strip().lower()
    if source == "static":
        return source, "hs300_snapshot"
    if source != "csmar":
        raise ValueError("未知数据源")
    if pool not in ("", "hs300", "a500", "zz1000", "all"):
        raise ValueError("未知 CSMAR 股票池")
    return source, pool or "zz1000"


def _keys(factor):
    from .repair_memory import fingerprint
    expr = str(factor.get("expression") or "").strip()
    _, shape = formula_keys(expr)
    if not shape:
        raise ValueError("无法登记表达式家族")
    source, pool = execution_scope(factor)
    current = dict(family_hash=content_hash([source, pool, shape]), formula_hash=fingerprint(expr))
    # Old immutable ledger rows stored hashes of the raw UI choice.
    aliases = {pool}
    if source == "static":
        aliases.update(("", "hs300", "zz1000", "a500", "all"))
    elif pool == "zz1000":
        aliases.add("")
    return current, {content_hash([source, value, shape]) for value in aliases}


def identity(factor):
    return _keys(factor)[0]


def reserve(events, card, factor, gate_error):
    """The authoritative reservation is made under dual_track's budget lock."""
    current, aliases = _keys(factor)
    rows = [e["campaign"] for e in events if e.get("kind") == "exploration_trial"
            and (e.get("campaign") or {}).get("family_hash") in aliases]
    requested=(card.get("exploration_budget") or {}).get("family_max_trials")
    if requested is not None and (type(requested) is not int or requested<1):
        raise gate_error("invalid_family_budget")
    frozen=min((r["limit"] for r in rows if r.get("limit") is not None), default=None)
    if frozen is not None and requested is not None and frozen!=requested:
        raise gate_error("family_budget_changed")
    limit=frozen or requested
    if limit and len(rows)>=limit:
        raise gate_error("family_budget_exhausted")
    counts=Counter(r["formula_hash"] for r in rows)
    duplicate=counts[current["formula_hash"]]
    counts.update([current["formula_hash"]])
    return dict(current, reservations=len(rows)+1, unique_formulas=len(counts),
                repeat_count=duplicate, limit=limit, remaining=limit-len(rows)-1 if limit else None)


def after_registration(registered_at: str, *, timeout_s: float = 1.0) -> str:
    """Wait for an actual later clock tick; never fabricate a start timestamp."""
    from certalpha import dual_track as dt
    registered = dt._parse_ts(registered_at)
    deadline = time.monotonic() + timeout_s
    while True:
        current = dt._now()
        if dt._parse_ts(current) > registered:
            return current
        if time.monotonic() >= deadline:
            raise dt.GateBlocked("clock_not_advancing",
                                 "系统时钟未晚于登记时点；未授予执行权，请检查时钟后重试")
        time.sleep(0.001)


def admit_prescreen(factor, run_id, registry, *, demo):
    """Register, check entry and atomically debit before either caller can dispatch."""
    from . import dual_track as dt
    registry_path = str(registry)
    hyp_id = str(factor.get("hyp_id") or f"EXP-{run_id}").strip()
    if not factor.get("hyp_id"):
        card = dict(title=str(factor.get("name") or factor.get("id") or hyp_id),
                    hypothesis=str(factor.get("hypothesis") or "未提供"),
                    exploration_budget=factor.get("exploration_budget") or
                        {"max_trials": 1, "source": "single_api_run"},
                    viewed_windows=factor.get("viewed_windows") or [
                        f"{factor.get('start_date') or 'default'}/{factor.get('end_date') or 'default'}"])
        if not demo:
            # Avoid orphan auto-registrations on obvious refusals. The locked check below
            # remains mandatory even if a concurrent caller passed this preview.
            reserve(dt._load_events(registry), card, factor, dt.GateBlocked)
        reg = dt.register_hypothesis(card, track="exploratory", registry_path=registry_path, hyp_id=hyp_id)
        started = after_registration(reg["registered_at"])
    else:
        started = dt._now()
    permit = dt.assert_run_entry(run_id, started, track="exploratory",
                                 hyp_id=hyp_id, registry_path=registry_path)
    trial = dt.consume_exploration_trial(hyp_id, run_id, registry_path=registry_path,
                                         factor=None if demo else factor)
    return dict(track="exploratory", hyp_id=hyp_id, startedAt=started,
                track_permit=permit, exploration_trial=trial)


def diagnostics(rec,history):
    current=(rec.get("exploration_trial") or {}).get("campaign")
    if not current:
        return None
    import json
    ids=set()
    counts=Counter()
    if history.is_file():
        with history.open(encoding="utf8") as stream:
            for line in stream:
                try:
                    row=json.loads(line)
                    if (row.get("demo") or row.get("evaluation_only") or
                            row.get("kind") not in ("ai_generate","prescreen") or
                            row.get("runId") in ids or row.get("runId")==rec["runId"]):
                        continue
                    key=identity(row.get("factor") or {})
                except (ValueError,TypeError,AttributeError,SyntaxError,RecursionError):
                    continue
                if current["family_hash"]==key["family_hash"]:
                    ids.add(row["runId"])
                    counts["generated" if row["kind"]=="ai_generate" else "submitted"]+=1
                    if row["kind"]=="prescreen":
                        counts["evaluated"]+=int(bool(row.get("evaluated")))
                        counts["rejected"]+=int(row.get("status")=="rejected")
    counts["evaluated"]+=int(bool(rec.get("evaluated")))
    counts["submitted"]+=1
    counts["rejected"]+=int(rec.get("status")=="rejected")
    report=(rec.get("result") or {}).get("statistical_report") or {}
    p=(report.get("ic") or {}).get("p_one_sided")
    n=max(current["reservations"],counts["submitted"])
    adjusted=min(1,p*n) if type(p) in (float,int) and math.isfinite(p) and 0<=p<=1 else None
    return dict(current, **{k:counts[k] for k in ("generated","submitted","evaluated","rejected")},
                observed_tests=n, descriptive_bonferroni=adjusted, formal_acceptance=False,
                note="同源同池、仅窗口不同的公式合并统计。校正仅描述已观察尝试，不能替代冻结候选清单或独立确认。")


def paired_navigation(baseline,candidate,increment,pool_hash,scope):
    """An advisory comparison of the fixed incumbent aggregate with the candidate."""
    import numpy as np
    from .kb_indexer import feedback_denial
    if feedback_denial(scope):
        raise ValueError("组合反馈时点不合规")
    if not baseline.index.equals(candidate.index) or not baseline.columns.equals(candidate.columns):
        raise ValueError("组合得分轴不一致")
    mask=np.isfinite(baseline)&np.isfinite(candidate)
    sample=mask.sum(axis=1)>=3
    a=baseline.where(mask).rank(axis=1)
    b=candidate.where(mask).rank(axis=1)
    corr=a.corrwith(b,axis=1)[sample].dropna()
    overlap=float(corr.abs().mean()) if len(corr)>=30 else None
    ci=increment.get("ci95")
    action="补齐共同样本和成本证据"
    if ci and len(ci)==2 and overlap is not None:
        if ci[1]<=0:
            action="暂停当前候选，检查换手、费用和交易设计"
        elif ci[0]<=0:
            action="净增量证据不足，优先检验不同机制"
        else:
            action="保留配对候选，复核压力成本和最弱分段"
    return dict(pool_hash=pool_hash,scope_hash=content_hash(scope),mean_abs_rank_corr=overlap,
                common_days=len(corr),common_cells=int(mask.to_numpy().sum()),
                net_increment=increment.get("delta_net_utility"),ci95=ci,
                fee_delta=increment.get("delta_explicit_fee"),turnover_delta=increment.get("delta_executed_turnover"),
                action=action,automatic_promotion=False,stress_status="待补全")


def cost_sensitivity(base, augmented):
    """Descriptive fixed-fill fee sensitivity only, not a new execution simulation."""
    import numpy as np
    from .trade_journal import validate_journal
    for j in (base,augmented):
        validate_journal(j)
    if base["dates"]!=augmented["dates"] or base["initial_cash_cents"]!=augmented["initial_cash_cents"]:
        raise ValueError("压力比较缺少相同日期或初始资金")
    def series(j):
        return np.array([[r["net_return"],(r["commission_cents"]+r["stamp_tax_cents"])/j["initial_cash_cents"]]
                         for r in j["daily"]],dtype=float)
    delta=series(augmented)-series(base)
    if len(delta)<60 or not np.isfinite(delta).all():
        return {"stress_status":"待补全"}
    groups=np.array_split(delta,3)
    return dict(stress_status="固定成交，额外扣除一份显式费用占初始资金的比例，按时间三等分",
                weakest_mean_increment=min(float(g[:,0].mean()) for g in groups),
                weakest_fee_stress=min(float((g[:,0]-g[:,1]).mean()) for g in groups))


def classify(snap):
    """Distinguish implementation, coverage and falsification before recommending a repair."""
    if not (snap.get("intent_probe") or {}).get("allowed",True):
        return "semantic","核对定义和窗口"
    if snap.get("data_gap") or snap.get("evaluated") is False:
        return "data_or_execution","补齐可评价数据或排查执行错误"
    rows=(snap.get("branch_feedback") or {}).get("rows",[])
    if any(r["status"]=="证据不足" for r in rows):
        return "incomparable","补齐共同样本与可比证据"
    if any(r["status"]=="被否证" for r in rows):
        return "falsified","停止沿用被否证的预期，重新提出假设"
    if snap.get("status")=="rejected":
        return "screen_rejected","检查预筛失败项及成本，不能推广到其他区间"
    return "exploratory","保持探索结论，等待独立验证"
