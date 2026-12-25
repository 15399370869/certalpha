"""Platform submission gate for generated factors.

This is deliberately **not** the cheap factor prescreen and **not** the
``factor_verdict`` final test.  It answers a narrower question: *does the
factor's portfolio-level evidence meet the platform's submission thresholds?*

Passing this gate is submission eligibility only.  It is not evidence of future
alpha, does not replace ``factor_verdict``, and does not authorize a trade.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping

SCHEMA = "factor-submission-gate/v1"
PASS = "PASS"
FAIL = "FAIL"
INSUFFICIENT = "INSUFFICIENT"
REVIEW = "REVIEW"
WARNING = ("平台提交门槛是资格筛选，不是收益保证；通过不替代 factor_verdict，"
           "不构成实盘授权。缺失证据一律不得推定通过。")

_STATUS_ZH = {PASS: "通过", FAIL: "失败", INSUFFICIENT: "证据不足",
              REVIEW: "需人工复核"}


@dataclass(frozen=True)
class SubmissionThresholds:
    sharpe_min: float = 1.25
    fitness_min: float = 1.0
    self_correlation_max: float = 0.7
    max_ic_correlation_max: float = 0.7
    review_ic_correlation_min: float = 0.5
    n_segments: int = 4
    min_positive_segment_fraction: float = 0.75
    param_ratios: tuple[float, ...] = (0.8, 0.9, 1.1, 1.2)
    max_param_failures: int = 1
    min_param_sharpe_ratio: float = 0.5
    data_version_rank_corr_min: float = 0.7
    residual_ic_min: float = 0.0
    residual_ic_t_min: float = 2.0
    residual_ic_pvalue_max: float = 0.05


DEFAULT_THRESHOLDS = SubmissionThresholds()


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _number(mapping: Mapping[str, Any], key: str) -> float | None:
    return _finite(mapping.get(key))


def _check(cid: str, state: str, detail: str, **metrics: Any) -> dict:
    return {"id": cid, "state": state, "detail": detail,
            "metrics": metrics}


def _fitness(sharpe: float, returns: float, turnover: float) -> float:
    """Platform formula: Sharpe * sqrt(|Returns| / max(Turnover, 0.125))."""
    return sharpe * math.sqrt(abs(returns) / max(turnover, 0.125))


def _state_for_min(value: float | None, minimum: float) -> str:
    if value is None:
        return INSUFFICIENT
    return PASS if value >= minimum else FAIL


def _state_for_max(value: float | None, maximum: float) -> str:
    if value is None:
        return INSUFFICIENT
    return PASS if value < maximum else FAIL


def evaluate_submission(metrics: Mapping[str, Any], *,
                        thresholds: SubmissionThresholds = DEFAULT_THRESHOLDS
                        ) -> dict:
    """Evaluate platform submission gates from a metrics mapping.

    Required scale conventions:
      * ``sharpe`` and ``fitness``: annualized, decimal ratio
      * ``returns``: annualized decimal return (0.15 = 15%)
      * ``turnover``: daily turnover as a fraction (0.20 = 20%)
      * correlations: Pearson/IC correlation, sign ignored for redundancy
      * ``segment_sharpes``: four independent period Sharpes
      * ``param_sharpes``: {0.8, 0.9, 1.1, 1.2: Sharpe}
    """
    m = dict(metrics or {})
    checks: list[dict] = []

    sharpe = _number(m, "sharpe")
    checks.append(_check(
        "sharpe_min", _state_for_min(sharpe, thresholds.sharpe_min),
        f"年化 Sharpe={sharpe!r}，要求 >= {thresholds.sharpe_min}",
        value=sharpe, threshold=thresholds.sharpe_min))

    # Fitness: prefer a supplied value, but cross-check it whenever returns and
    # turnover are also supplied.  A contradiction is insufficient evidence.
    returns = _number(m, "returns")
    turnover = _number(m, "turnover")
    supplied_fitness = _number(m, "fitness")
    computed_fitness = None
    fitness_detail = ""
    fitness_state = INSUFFICIENT
    if (sharpe is not None and returns is not None and turnover is not None
            and turnover >= 0):
        computed_fitness = _fitness(sharpe, returns, turnover)
        fitness_detail = (f"由 Sharpe={sharpe}、Returns={returns}、"
                          f"Turnover={turnover} 按平台公式计算")
    if supplied_fitness is None and computed_fitness is None:
        checks.append(_check(
            "fitness_min", INSUFFICIENT,
            "缺 fitness，且无法由 returns/turnover 计算"))
    elif supplied_fitness is not None and computed_fitness is not None and not math.isclose(
            supplied_fitness, computed_fitness, rel_tol=1e-6, abs_tol=1e-6):
        checks.append(_check(
            "fitness_min", INSUFFICIENT,
            f"fitness 输入不一致：supplied={supplied_fitness}, "
            f"computed={computed_fitness:.6f}",
            supplied=supplied_fitness, computed=computed_fitness))
    else:
        fitness = supplied_fitness if supplied_fitness is not None else computed_fitness
        fitness_state = _state_for_min(fitness, thresholds.fitness_min)
        checks.append(_check(
            "fitness_min", fitness_state,
            f"Fitness={fitness:.6f}，要求 >= {thresholds.fitness_min}；{fitness_detail}",
            value=fitness, threshold=thresholds.fitness_min,
            computed=computed_fitness))

    self_corr = _number(m, "self_correlation")
    self_corr_abs = abs(self_corr) if self_corr is not None else None
    checks.append(_check(
        "self_correlation_max",
        _state_for_max(self_corr_abs, thresholds.self_correlation_max),
        f"|自相关|={self_corr_abs!r}，要求 < {thresholds.self_correlation_max}",
        value=self_corr_abs, threshold=thresholds.self_correlation_max))

    raw_segments = m.get("segment_sharpes")
    segments = ([_finite(x) for x in raw_segments]
                if isinstance(raw_segments, (list, tuple)) else [])
    segments = [x for x in segments if x is not None]
    if len(segments) < thresholds.n_segments:
        checks.append(_check(
            "segment_stability", INSUFFICIENT,
            f"有效子段 Sharpe={len(segments)}，要求至少 {thresholds.n_segments}",
            value=len(segments), threshold=thresholds.n_segments))
    else:
        positive = sum(x > 0 for x in segments)
        required = math.ceil(len(segments) * thresholds.min_positive_segment_fraction)
        state = PASS if positive >= required else FAIL
        checks.append(_check(
            "segment_stability", state,
            f"正 Sharpe 子段={positive}/{len(segments)}，要求 >= {required}",
            value=positive, threshold=required,
            segments=segments))

    raw_params = m.get("param_sharpes")
    params: dict[float, float | None] = {}
    if isinstance(raw_params, Mapping):
        for key, value in raw_params.items():
            ratio = _finite(key)
            if ratio is not None:
                params[ratio] = _finite(value)
    missing_params = [r for r in thresholds.param_ratios
                      if params.get(r) is None]
    if sharpe is None:
        checks.append(_check(
            "parameter_sensitivity", INSUFFICIENT,
            "缺基准 Sharpe，无法判断参数敏感性"))
    elif missing_params:
        checks.append(_check(
            "parameter_sensitivity", INSUFFICIENT,
            f"缺参数档 Sharpe: {missing_params}",
            missing=missing_params))
    else:
        failures = [r for r in thresholds.param_ratios
                    if params[r] <= 0
                    or params[r] < thresholds.min_param_sharpe_ratio * sharpe]
        state = PASS if len(failures) <= thresholds.max_param_failures else FAIL
        checks.append(_check(
            "parameter_sensitivity", state,
            f"失效参数档={failures}，最多允许 {thresholds.max_param_failures} 个；"
            f"单档下限={thresholds.min_param_sharpe_ratio}×基准 Sharpe",
            failures=failures, threshold=thresholds.max_param_failures))

    rank_corr = _number(m, "data_version_rank_corr")
    checks.append(_check(
        "data_version_stability",
        _state_for_min(rank_corr, thresholds.data_version_rank_corr_min),
        f"数据版本秩相关={rank_corr!r}，要求 >= "
        f"{thresholds.data_version_rank_corr_min}",
        value=rank_corr, threshold=thresholds.data_version_rank_corr_min))

    max_ic_corr = _number(m, "max_ic_corr")
    max_ic_abs = abs(max_ic_corr) if max_ic_corr is not None else None
    if max_ic_abs is None:
        corr_state = INSUFFICIENT
    elif max_ic_abs >= thresholds.max_ic_correlation_max:
        corr_state = FAIL
    elif max_ic_abs >= thresholds.review_ic_correlation_min:
        corr_state = REVIEW
    else:
        corr_state = PASS
    checks.append(_check(
        "incremental_correlation", corr_state,
        f"|最大 IC 相关|={max_ic_abs!r}；<{thresholds.max_ic_correlation_max} "
        f"才可自动通过，{thresholds.review_ic_correlation_min}-"
        f"{thresholds.max_ic_correlation_max} 需人工判断",
        value=max_ic_abs, threshold=thresholds.max_ic_correlation_max))

    residual_ic = _number(m, "residual_ic")
    residual_t = _number(m, "residual_ic_t")
    residual_p = _number(m, "residual_ic_pvalue")
    if residual_ic is None:
        residual_state = INSUFFICIENT
        residual_detail = "缺正交化残差 IC"
    elif residual_ic <= thresholds.residual_ic_min:
        residual_state = FAIL
        residual_detail = (f"残差 IC={residual_ic}，要求 > "
                           f"{thresholds.residual_ic_min}")
    elif residual_p is not None:
        residual_state = (PASS if residual_p <= thresholds.residual_ic_pvalue_max
                          else FAIL)
        residual_detail = (f"残差 IC={residual_ic}, p={residual_p}，要求 p <= "
                           f"{thresholds.residual_ic_pvalue_max}")
    elif residual_t is not None:
        residual_state = (PASS if residual_t >= thresholds.residual_ic_t_min
                          else FAIL)
        residual_detail = (f"残差 IC={residual_ic}, t={residual_t}，要求 t >= "
                           f"{thresholds.residual_ic_t_min}")
    else:
        residual_state = INSUFFICIENT
        residual_detail = "残差 IC 为正，但缺 t 值或 p 值，不能判定显著"
    checks.append(_check(
        "residual_ic_significance", residual_state, residual_detail,
        value=residual_ic, t=residual_t, pvalue=residual_p))

    states = {c["state"] for c in checks}
    if FAIL in states:
        status = FAIL
    elif INSUFFICIENT in states:
        status = INSUFFICIENT
    elif REVIEW in states:
        status = REVIEW
    else:
        status = PASS

    informational = {
        key: m.get(key) for key in
        ("returns", "turnover", "max_drawdown", "margin")
        if key in m
    }
    return {
        "schema": SCHEMA,
        "status": status,
        "status_zh": _STATUS_ZH[status],
        "auto_submit_allowed": status == PASS,
        "warning": WARNING,
        "checks": checks,
        "informational": informational,
        "thresholds": asdict(thresholds),
        "claim_boundary": (
            "仅表示达到平台提交资格；不证明未来收益、不替代因子终审、"
            "不构成实盘或交易授权。"),
    }


def render_submission_gate(report: Mapping[str, Any]) -> str:
    lines = [f"[平台提交闸门：{report.get('schema', SCHEMA)}] "
             f"{report.get('warning', WARNING)}",
             f"结论: {report.get('status')} / {report.get('status_zh')}；"
             f"自动提交={report.get('auto_submit_allowed')}"]
    for item in report.get("checks", []):
        lines.append(f"- {item['state']:<12} {item['id']}: {item['detail']}")
    if report.get("informational"):
        lines.append(f"参考指标: {report['informational']}")
    lines.append("边界: 通过只代表达到提交门槛，不代表因子有效或可实盘。")
    return "\n".join(lines)
