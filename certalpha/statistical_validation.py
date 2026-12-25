"""Versioned inference for daily IC and reconciled, simulated net returns.

Computing a statistic never certifies sample independence or execution realism.
Campaign inputs must cover a registered roster, including unsuccessful trials.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from statistics import NormalDist
from typing import Mapping

import numpy as np
import pandas as pd

from .evaluation_protocol import content_hash


@dataclass(frozen=True)
class InferencePolicy:
    version: str = "daily-inference/1.0.0"
    horizon: int = 5
    min_obs: int = 60
    lag: int | None = None
    alpha: float = 0.05
    block_size: int = 20
    bootstrap_draws: int = 999
    seed: int = 42

    def __post_init__(self):
        for key in ("horizon", "min_obs", "block_size", "bootstrap_draws"):
            v = getattr(self, key)
            if type(v) is not int or v <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if self.min_obs < 3 or not 0 < self.alpha < 1:
            raise ValueError("invalid sample size or alpha")
        if self.version != "daily-inference/1.0.0":
            raise ValueError("unsupported inference protocol version")
        if self.lag is not None and (type(self.lag) is not int or self.lag < self.horizon - 1):
            raise ValueError("HAC lag must cover overlapping labels: lag >= horizon - 1")


def insufficient(reason: str, **details) -> dict:
    return {"status": "insufficient", "reason": reason, **details}


def hac_mean(values, *, direction: int | None, policy: InferencePolicy,
             null_mean: float = 0.0) -> dict:
    """One-sided mean test and two-sided CI; missing rows keep their time slots.

    Bartlett covariances use the common n denominator. Missing pairs contribute
    zero to the sandwich score; validity still requires a defensible missingness
    process. Constant series and nonpositive variance are not evidence of pass.
    """
    if type(direction) is not int or direction not in (-1, 1):
        return insufficient("冻结方向缺失；禁止按本次结果自动翻转方向")
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or np.isinf(x).any():
        return insufficient("序列维度非法或含无穷值")
    valid = np.isfinite(x)
    n = int(valid.sum())
    if n < policy.min_obs:
        return insufficient("有效观测不足", n=n, min_obs=policy.min_obs)
    signed = direction * x
    mean = float(signed[valid].mean())
    lag = policy.lag if policy.lag is not None else max(
        policy.horizon - 1, int(math.floor(4 * (n / 100) ** (2 / 9))))
    if len(x) <= lag + 2:
        return insufficient("序列不足以支持所要求的 HAC 滞后", n=n, lag=lag)
    scores = np.where(valid, signed - mean, 0.0)
    variance = float(scores @ scores)
    if variance <= 1e-24:
        return insufficient("序列方差为零，不能估计显著性", n=n)
    for k in range(1, lag + 1):
        variance += 2 * (1 - k / (lag + 1)) * float(scores[k:] @ scores[:-k])
    if not math.isfinite(variance) or variance <= 0:
        return insufficient("HAC 长期方差不可估", n=n, lag=lag)
    se = math.sqrt(variance) / n
    naive_se = float(signed[valid].std(ddof=1)) / math.sqrt(n)
    z = (mean - null_mean) / se
    p = 0.5 * math.erfc(z / math.sqrt(2))
    critical = NormalDist().inv_cdf(1 - policy.alpha / 2)
    lo, hi = mean - critical * se, mean + critical * se
    status = "pass" if mean > null_mean and p <= policy.alpha else (
        "fail" if hi <= null_mean else "insufficient")
    return {"status": status, "method": "Newey-West Bartlett asymptotic normal",
            "direction": direction, "mean": mean, "raw_mean": float(x[valid].mean()),
            "se_hac": se, "z_hac": z, "p_one_sided": p, "ci_lower": lo,
            "ci_upper": hi, "confidence": 1 - policy.alpha, "null_mean": null_mean,
            "n": n, "calendar_rows": len(x), "missing": int((~valid).sum()),
            "hac_lag": lag, "horizon": policy.horizon, "policy": asdict(policy),
            "z_naive": (mean - null_mean) / naive_se,
            "se_naive": naive_se,
            "reason": "" if status != "insufficient" else "尚不能区分正效应与零效应"}


def block_mean_ci(values, policy: InferencePolicy) -> dict:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or len(x) < policy.min_obs:
        return insufficient("区块重抽样需要连续、完整且足量的日收益")
    b = max(policy.block_size, policy.horizon)
    if len(x) < 4 * b:
        return insufficient("样本不足四个区块", block_size=b, n=len(x))
    rng = np.random.default_rng(policy.seed)
    means = []
    for _ in range(policy.bootstrap_draws):
        starts = rng.integers(0, len(x), size=math.ceil(len(x) / b))
        idx = ((starts[:, None] + np.arange(b)) % len(x)).ravel()[:len(x)]
        means.append(float(x[idx].mean()))
    lo, hi = np.quantile(means, [policy.alpha / 2, 1 - policy.alpha / 2])
    return {"status": "computed", "method": "circular moving-block percentile CI",
            "ci_lower": float(lo), "ci_upper": float(hi), "block_size": b,
            "draws": policy.bootstrap_draws, "seed": policy.seed,
            "scope": "stationarity/dependence assumptions required; not selection corrected"}


def evaluate_campaign(roster: Mapping, records: Mapping, *, target: str,
                      policy: InferencePolicy) -> dict:
    """Derive p-values and Sharpe dispersion from all registered candidates.

    The roster binds candidate identities, window, costs and protocol; its hash
    detects accidental changes, not a trusted timestamp or proof of completeness.
    Rejected/uncomputable candidates stay in records and prevent a formal pass.
    """
    missing = insufficient("缺完整同口径试验集合及其原始 IC/净收益序列")
    result = {k: dict(missing) for k in ("fdr", "bonferroni", "dsr", "pbo", "reality_check")}
    try:
        body = {k: v for k, v in roster.items() if k != "sha256"}
        ids = roster["candidate_ids"]
        if roster.get("sha256") != content_hash(body):
            raise ValueError("候选清单哈希不匹配")
        if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)):
            raise ValueError("候选清单为空或重复")
        if set(ids) != set(records) or target not in ids:
            raise ValueError("试验记录与冻结候选集合不一致（含未入选/失败尝试）")
        for key in ("campaign_id", "protocol_hash", "data_hash", "cost_hash", "universe_hash"):
            if not isinstance(roster.get(key), str) or not roster[key]:
                raise ValueError(f"缺集合身份: {key}")
        dates = roster["dates"]
        ix = pd.DatetimeIndex(dates)
        if not len(ix) or ix.hasnans or ix.has_duplicates or not ix.is_monotonic_increasing:
            raise ValueError("日期重复或未递增")
        ic_dates = roster.get("ic_dates", dates)
        ic_ix = pd.DatetimeIndex(ic_dates)
        if not len(ic_ix) or ic_ix.hasnans or ic_ix.has_duplicates or not ic_ix.is_monotonic_increasing:
            raise ValueError("IC 信号日期重复或未递增")
        for ident in ids:
            record = records[ident]
            if record.get("roster_sha256") != roster["sha256"]:
                raise ValueError(f"{ident} 未绑定候选清单")
            if record.get("dates") != dates:
                raise ValueError(f"{ident} 日期不一致，禁止事后交集裁剪")
            if record.get("ic_dates", dates) != ic_dates:
                raise ValueError(f"{ident} IC 信号日期不一致")
    except (KeyError, TypeError, ValueError) as exc:
        return {k: insufficient(str(exc)) for k in result}

    pvals = {}
    for ident in ids:
        rec = records[ident]
        raw = rec.get("ic_series", [])
        try:
            stat = hac_mean(raw, direction=rec.get("direction"), policy=policy)
        except (TypeError, ValueError):
            break
        if len(raw) != len(ic_dates) or "p_one_sided" not in stat:
            break
        pvals[ident] = stat["p_one_sided"]
    if len(pvals) == len(ids):
        from .factor_verdict import benjamini_hochberg
        q = benjamini_hochberg(pvals)
        result["fdr"] = {"status": "computed", "method": "BH",
                         "q_value": q[target], "pvalues": pvals, "qvalues": q,
                         "n_candidates": len(ids),
                         "claim_boundary": "仅冻结候选集；BH 依赖条件及自适应搜索有效性须另行证明"}
        corrected = {key: min(1.0, value * len(ids)) for key, value in pvals.items()}
        result["bonferroni"] = {"status": "computed", "method": "Bonferroni FWER",
            "p_adjusted": corrected[target], "adjusted_pvalues": corrected,
            "n_candidates": len(ids), "raw_p_threshold": policy.alpha / len(ids)}
    try:
        net = pd.DataFrame({ident: records[ident]["net_returns"] for ident in ids}, index=ix)
        if not np.isfinite(net.to_numpy(dtype=float)).all() or len(net) < policy.min_obs:
            raise ValueError("净收益缺失、非有限或样本不足；禁止删掉失败配置")
        for ident in ids:
            rec = records[ident]
            from .trade_journal import validate_journal
            returns = validate_journal(rec["journal"])
            if rec['journal'].get('complete') is not True:
                raise ValueError('不完整回放前缀不得参与配置选择检验')
            for key in ("protocol_hash", "data_hash", "cost_hash", "universe_hash"):
                if rec['journal']['identity'].get(key) != roster[key]:
                    raise ValueError(f"交易账本与候选集 {key} 不同")
            if rec["journal"]["dates"] != dates or not np.allclose(returns, net[ident], rtol=0, atol=1e-12):
                raise ValueError("净收益与交易账本不一致")
        sd = net.std(ddof=1)
        if (sd <= 1e-12).any():
            raise ValueError("存在零方差配置，保留记录并标记条件不足")
        daily_sr = net.mean() / sd
        from .fullcheck import deflated_sharpe, cscv_pbo
        if len(ids) >= 5:
            dsr = deflated_sharpe(net[target], len(ids), trials_sharpe_series=daily_sr.tolist())
            result["dsr"] = {"status": "computed" if dsr.sr_std_estimated else "insufficient",
                             "probability": dsr.dsr_probability, "input": "daily net strategy returns",
                             "n_trials": len(ids), "sharpe_units": "daily",
                             "claim_boundary": "候选依赖及收益时序依赖仍需评估；不证明独立确认"}
        if len(ids) >= 2 and len(net) >= max(64, 4 * policy.block_size):
            result["pbo"] = {"status": "computed", **cscv_pbo(net),
                             "scope": "registered configuration matrix only"}
            from .search_governance import bootstrap_reality_check
            result["reality_check"] = bootstrap_reality_check(net,
                n_bootstrap=policy.bootstrap_draws, block_size=max(policy.block_size, policy.horizon),
                seed=policy.seed, min_obs=policy.min_obs)
    except (KeyError, ValueError, TypeError) as exc:
        for key in ("dsr", "pbo", "reality_check"):
            result[key] = insufficient(str(exc))
    return result


def bind_current_trial(campaign, *, target, ic_series, direction, journal):
    """A frozen winning record must be exactly the run being adjudicated."""
    if not campaign:
        return insufficient("缺冻结完整试验集合")
    try:
        rec = campaign["records"][target]
        dates = pd.DatetimeIndex(ic_series.index).strftime("%Y-%m-%d").tolist()
        if rec.get("ic_dates", rec.get("dates")) != dates:
            raise ValueError("当前 IC 信号日期与冻结记录不一致，禁止交集裁剪")
        if rec.get("direction") != direction:
            raise ValueError("当前方向与冻结试验方向不符")
        x, y = np.asarray(ic_series, dtype=float), np.asarray(rec["ic_series"], dtype=float)
        if x.shape != y.shape or not np.allclose(x, y, atol=1e-12, rtol=0, equal_nan=True):
            raise ValueError("当前 IC 与冻结候选记录不一致")
        from .trade_journal import validate_journal
        validate_journal(journal)
        validate_journal(rec["journal"])
        if journal["sha256"] != rec["journal"]["sha256"]:
            raise ValueError("当前交易账本与冻结目标候选不一致")
        return {"status": "pass", "target": target, "journal_sha256": journal["sha256"]}
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        return insufficient(str(exc))


def apply_statistical_gates(fullcheck, report, binding, *, dsr_pass=.95, pbo_max=.5):
    """Promote validated net-strategy statistics, never IC pseudo-Sharpe.

    These are development gates. Passing does not establish independence,
    authentic market vintages, opening fills or incremental utility.
    """
    from .fullcheck import _tri_state_verdict
    gates = fullcheck["gates"]
    bound = binding.get("status") == "pass"
    def threshold(key, value, limit, lower=False):
        part = report.get(key, {})
        if not bound or part.get("status") != "computed":
            return "inconclusive"
        number = part.get(value)
        if not isinstance(number, (float, int)) or not math.isfinite(number):
            return "inconclusive"
        return bool(number >= limit if lower else number <= limit)
    gates["current_trial_bound"] = True if bound else "inconclusive"
    for key in ("ic", "net_return"):
        status = report.get(key, {}).get("status")
        gates[key + "_hac_ok"] = (status == "pass") if bound and status in ("pass", "fail") else "inconclusive"
    alpha = report["policy"]["alpha"]
    gates["multiple_testing_ok"] = threshold("bonferroni", "p_adjusted", alpha)
    gates["dsr_ok"] = threshold("dsr", "probability", dsr_pass, lower=True)
    gates["pbo_ok"] = threshold("pbo", "pbo", pbo_max)
    gates["search_reality_check_ok"] = threshold("reality_check", "p_value", alpha)
    if bound:
        fullcheck["dsr"] = {**report["dsr"], "sr_std_estimated": report["dsr"].get("status") == "computed"}
        fullcheck["pbo"] = report["pbo"] if report["pbo"].get("status") == "computed" else None
    fullcheck["statistical_binding"] = binding
    fullcheck["suggest_verdict"] = _tri_state_verdict(gates)
    report["development_verdict"] = fullcheck["suggest_verdict"]
    report["missing_requirements"] = [name for name, status in gates.items() if status == "inconclusive"]
    return fullcheck


def statistical_report(ic_series, *, direction: int | None, policy: InferencePolicy,
                       journal: dict | None = None, roster: dict | None = None,
                       records: dict | None = None, target: str = "") -> dict:
    result = {"schema": "certalpha.statistical-report/v1", "policy": asdict(policy),
              "ic": hac_mean(ic_series, direction=direction, policy=policy),
              "net_return": insufficient("缺可对账的净收益/交易费用账本"),
              "block_bootstrap": insufficient("缺可对账的日收益"),
              "independent_confirmation": "not_established"}
    if journal:
        try:
            from .trade_journal import validate_journal
            net = validate_journal(journal)
            if journal.get('complete') is not True:
                raise ValueError('回放中止：仅保留对账前缀，不计算完整区间净收益显著性')
            # Portfolio returns are daily P&L, not overlapping h-day labels.
            daily_policy = InferencePolicy(**{**asdict(policy), "horizon": 1})
            result["net_return"] = hac_mean(net, direction=1, policy=daily_policy)
            result["net_return"]["return_kind"] = "long_only simulated net daily portfolio return"
            result["net_return"]["journal_sha256"] = journal["sha256"]
            result["block_bootstrap"] = block_mean_ci(net, policy)
        except (ValueError, KeyError, TypeError) as exc:
            result["net_return"] = insufficient(str(exc))
    result.update(evaluate_campaign(roster or {}, records or {}, target=target, policy=policy))
    result["formal_verdict"] = "insufficient"
    result["claim_boundary"] = "统计计算与独立确认分离；缺可信独立样本、完整搜索和执行时点证据不得正式放行"
    return result
