"""Production formula/postprocessing/execution replay; not a D2 adapter.

The engine still uses the registered daily execution protocol. A passing replay
does not attest vendor vintages, native I/O isolation or actual opening fills.
"""
from __future__ import annotations

import pandas as pd

from .confirmation_evidence import temporal_tables
from .factor_postprocess import postprocess_factor
from .full_pipeline_lookahead import PipelineSnapshot, FIT_STAGES, _frame_hash
from .portfolio_execution import run_portfolio_execution


def make_formula_runner(spec, cfg, panel, evidence, *, corporate_actions, universe_mask=None):
    from .orchestrator import compile_expression
    available, versions, decisions = temporal_tables(evidence, panel)
    direction = spec.params.get("direction")
    if type(direction) is not int or direction not in (-1, 1):
        raise ValueError("公式回放需要冻结方向")
    if corporate_actions is None:
        raise ValueError("公式执行回放缺公司行动查询结果")
    if universe_mask is not None:
        expected = universe_mask.reindex_like(panel["universe_member"])
        if expected.isna().any().any() or not expected.astype(bool).equals(panel["universe_member"].astype(bool)):
            raise ValueError("外部股票池掩码与时点台账面板不一致；需统一来源后再回放")

    def runner(explicit_panel, as_of):
        # Compile and transform the supplied full/prefix/perturbed input, then
        # select historical output. Slicing before computation would conceal
        # noncausal expressions or full-sample postprocessing.
        raw_factor = compile_expression(spec, explicit_panel)(explicit_panel)
        final, transforms, _ = postprocess_factor(raw_factor, explicit_panel, cfg)
        raw = explicit_panel.loc[:as_of].copy()
        f = final.loc[:as_of].copy()
        ca = [r for r in corporate_actions if pd.Timestamp(r["ex_date"]) <= as_of]
        start = getattr(cfg, "factor_evaluation_start", "") or raw.index[0]
        execution = run_portfolio_execution(
            f.loc[start:] * direction, raw.loc[start:], corporate_actions=ca,
            history_panel=raw.loc[raw.index < pd.Timestamp(start)].tail(20),
            trading_design=spec.params.get("trading_design"))
        journal = execution["trade_journal"]
        targets = [t for day in journal["days"] for t in day["targets"]]
        scopes = {key: {"mode": "not_used", "reason": "fixed formula route; no fitted transformer/model or feature selection"}
                  for key in FIT_STAGES}
        # These cross-sectional estimators fit only their current day's data.
        # Store input/output state hashes at each actual fit, with source times.
        for key, enabled, output in (
            ("winsorized", cfg.winsorize, transforms["winsorized"]),
            ("neutralized", cfg.neutralize_amount, final)):
            if enabled:
                events = []
                for day in raw.index:
                    if not output.loc[day].notna().any():
                        continue
                    stamps = available.loc[:day].where(raw.loc[:day].notna()).to_numpy().ravel()
                    stamps = [v for v in stamps if pd.notna(v)]
                    feature_time = max(pd.Timestamp(v) for v in stamps)
                    events.append({"fit_time": str(decisions.loc[day]),
                        "max_feature_available_at": str(feature_time), "uses_labels": False,
                        "state_sha256": _frame_hash(output.loc[[day]]),
                        "state_kind": "same-day fitted output; no persistent learned state"})
                if not events:
                    raise ValueError(f"{key}: no finite fitted observations")
                scopes[key] = {"mode": "fitted", "events": events}
        unused = {"mode": "not_used", "reason": "formula route; no trained model/PCA/feature selection"}
        return PipelineSnapshot(as_of, {
            "raw_data": raw, "universe": raw["universe_member"],
            "cleaned": raw, "filled": {"mode": "not_used", "reason": "no imputation"},
            "winsorized": transforms["winsorized"].loc[:as_of],
            "standardized": {"mode": "not_used", "reason": "no scaling"},
            "neutralized": f, "factor_value": f,
            "cross_section_rank": f.rank(axis=1, pct=True),
            "selected_features": unused, "pca_features": unused,
            "model_prediction": f, "signal": f * direction,
            "selected_assets": [{"signal_date": t["signal_date"], "instrument": t["instrument"]} for t in targets],
            "portfolio_weights": targets,
            "orders": [o for day in journal["days"] for o in day["orders"]],
            "holdings": journal["positions"],
        }, {"pipeline_version": "formula-confirmation-replay/v1", "random_seed": int(cfg.seed),
            "hyperparameters": {"expression": spec.expression, "direction": direction,
                                "execution_protocol_hash": execution["protocol_hash"]},
            "training_end": as_of, "training_kind": "not_used_fixed_formula",
            "decision_time": decisions.loc[as_of],
            "input_available_at": available.loc[:as_of],
            "input_version_ids": versions.loc[:as_of], "fit_scope": scopes})
    return runner
