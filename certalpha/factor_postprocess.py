"""One implementation for production factor postprocessing and prefix replay.

This audits the explicit panel, not the vintage correctness of its source.
No filling, scaling, industry neutralization or model fitting is implied.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .full_pipeline_lookahead import _compare_value, _frame_hash, select_probe_dates


def postprocess_factor(factor, panel, cfg):
    if getattr(cfg, 'preprocessing', None) is not None:
        from .preprocessing import apply_preprocessing
        if cfg.winsorize or cfg.neutralize_amount:
            raise ValueError('explicit preprocessing conflicts with legacy switches')
        return apply_preprocessing(factor, panel, cfg.preprocessing)
    from .neutralize import winsorize, build_size_proxy, cross_sectional_neutralize

    stages = {"raw_factor": factor.copy(deep=True)}
    diagnostics = {}
    if cfg.winsorize:
        factor = winsorize(factor, cfg.winsorize_lower, cfg.winsorize_upper)
        diagnostics["winsorize"] = {
            "lower": cfg.winsorize_lower, "upper": cfg.winsorize_upper}
    stages["winsorized"] = factor.copy(deep=True)
    if cfg.neutralize_amount:
        if not isinstance(panel.columns, pd.MultiIndex) or "amount" not in panel.columns.get_level_values(0):
            raise ValueError("neutralize_amount=True 但面板无 amount 字段")
        proxy = build_size_proxy(panel["amount"])
        factor, diagnostics["neutralize"] = cross_sectional_neutralize(factor, proxy)
        stages["neutralization_covariate"] = proxy
    stages["final_factor"] = factor
    stages["cross_section_rank"] = factor.rank(axis=1, pct=True)
    return factor, stages, diagnostics


def replay_postprocessed_factor(factor_fn, panel, cfg, probe_dates=None):
    """Return the actual audited production output; errors never count as pass.

    The callback must rebuild expression execution from its argument; neither
    fitted transformers nor precomputed factors may be captured from full data.
    All common-prefix rows, NaN patterns, axes and ranks are compared.
    """
    report = {"schema": "certalpha-final-factor-prefix-v2", "verdict": "not_evaluated",
              "scope": "expression + configured preprocessing + ranks (explicit input panel only)",
              "source_vintages_verified": False, "model_training_verified": False,
              "future_perturbation": "finite future inputs multiplied by seeded random factors in [0.3, 1.7]",
              "points": [], "errors": [], "input_sha256": _frame_hash(panel)}
    final = None
    diagnostics = {}
    try:
        final, full, diagnostics = postprocess_factor(factor_fn(panel.copy(deep=True)), panel, cfg)
        if probe_dates is None:
            dates = select_probe_dates(panel.index, n_probes=8, seed=int(cfg.seed),
                                       min_history=min(20, len(panel) - 2))
        else:
            dates = []
            for value in probe_dates:
                if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
                    if value < 0 or value >= len(final.index):
                        raise ValueError("invalid final-factor probe position")
                    dates.append(final.index[int(value)])
                else:
                    dates.append(pd.Timestamp(value))
        if not dates or len(set(dates)) != len(dates) or any(d not in panel.index for d in dates):
            raise ValueError("invalid or duplicate probe dates")
        if not any(d < panel.index[-1] for d in dates):
            raise ValueError("need a nonterminal probe")
        informative = 0
        for probe_number, date in enumerate(dates):
            prefix = panel.loc[:date].copy(deep=True)
            _, cut, _ = postprocess_factor(factor_fn(prefix.copy(deep=True)), prefix, cfg)
            _, again, _ = postprocess_factor(factor_fn(prefix.copy(deep=True)), prefix, cfg)
            comparisons = {name: _compare_value(value.loc[:date], cut[name])
                           for name, value in full.items()}
            perturb_comparisons = None
            if date < panel.index[-1]:
                perturbed = panel.copy(deep=True)
                tail = perturbed.index > date
                rng = np.random.default_rng(int(cfg.seed) + 1009 * (probe_number + 1))
                # Numeric measures and categorical/PIT states both participate.
                # Never cast industry labels or listing dates to floating point.
                state_fields = {'universe_member', 'is_listed', 'is_delisted', 'is_st', 'is_suspended', 'has_market_row'}
                numeric = [col for col, dtype in perturbed.dtypes.items()
                           if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
                           and (col[0] if isinstance(col, tuple) else col) not in state_fields]
                numeric_set = set(numeric)
                integer = [col for col in numeric if pd.api.types.is_integer_dtype(perturbed[col].dtype)]
                numeric = [col for col in numeric if col not in set(integer)]
                other = [col for col in perturbed.columns if col not in numeric_set]
                arr = perturbed.loc[tail, numeric].to_numpy(dtype=float, copy=True)
                perturbed.loc[tail, numeric] = np.where(np.isfinite(arr), arr*rng.uniform(.3, 1.7, arr.shape), arr)
                for col in integer:
                    dtype = perturbed[col].dtype
                    bounds = np.iinfo(getattr(dtype, 'numpy_dtype', dtype))
                    values = perturbed.loc[tail, col].to_numpy(dtype=float, na_value=np.nan)
                    changed = np.clip(np.rint(values*rng.uniform(.3, 1.7, len(values))),
                                      bounds.min, np.nextafter(float(bounds.max), -np.inf))
                    perturbed.loc[tail, col] = pd.array(changed, dtype=dtype)
                perturbed.loc[tail, other] = perturbed.loc[tail, other].iloc[::-1].to_numpy()
                _, changed, _ = postprocess_factor(
                    factor_fn(perturbed.copy(deep=True)), perturbed, cfg)
                perturb_comparisons = {
                    name: _compare_value(value.loc[:date], changed[name].loc[:date])
                    for name, value in full.items()}
            deterministic = all(_compare_value(cut[k], again[k])["equal"] for k in cut)
            if not deterministic:
                raise ValueError("postprocessing replay is nondeterministic")
            if date < panel.index[-1] and np.isfinite(cut["final_factor"].to_numpy(float)).any():
                informative += 1
            prefix_equal = all(v["equal"] for v in comparisons.values())
            perturb_equal = (None if perturb_comparisons is None else
                             all(v["equal"] for v in perturb_comparisons.values()))
            report["points"].append({"as_of": str(date), "comparisons": comparisons,
                                     "future_perturb_comparisons": perturb_comparisons,
                                     "prefix_equal": prefix_equal,
                                     "future_perturb_equal": perturb_equal,
                                     "equal": prefix_equal and perturb_equal is not False})
        if not informative:
            raise ValueError("no finite nonterminal final-factor observations")
        report["verdict"] = "passed" if all(p["equal"] for p in report["points"]) else "failed"
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        if any(not p["equal"] for p in report["points"]):
            report["verdict"] = "failed"
    return final, diagnostics, report
